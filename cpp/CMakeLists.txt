# Tests pass paths between u8 filesystem literals and ordinary UTF-8 API
# strings. Compile both sides with the same encoding on every Windows host.
if(MSVC)
  add_compile_options(/utf-8)
endif()

# Each context registers its public services once for the SDK, pybind11 and CTest.
add_library(proofline_kernel STATIC)
add_library(proofline::kernel ALIAS proofline_kernel)
# The engine is the complete SDK. Keep the original target so independent
# consumers retain the same include, link and C++ standard contract.
add_library(proofline_engine INTERFACE)
add_library(proofline::engine ALIAS proofline_engine)
target_link_libraries(proofline_engine INTERFACE proofline::kernel)
set_target_properties(proofline_engine PROPERTIES EXPORT_NAME engine)
target_compile_features(proofline_kernel PUBLIC cxx_std_23)
target_sources(proofline_kernel PUBLIC FILE_SET HEADERS BASE_DIRS include)
set_target_properties(proofline_kernel PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  EXPORT_NAME kernel
)
if(MSVC)
  target_compile_options(proofline_kernel PRIVATE /permissive-)
endif()

function(proofline_check context suite name)
  if(BUILD_TESTING)
    add_executable(test_${name} tests/${context}/${name}.cpp)
    target_link_libraries(test_${name} PRIVATE proofline::kernel)
    target_compile_options(test_${name} PRIVATE "$<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>")
    add_test(NAME ${suite}.${name} COMMAND test_${name})
  endif()
endfunction()

# A context publishes a typed native use case, optionally exposed to a host.
# Keep the C++-only SDK usable without importing Python or the binding headers.
function(proofline_service context name)
  cmake_parse_arguments(PARSE_ARGV 2 service "NO_BINDING;PRIMITIVE" "" "SOURCES;HEADERS")
  if(service_UNPARSED_ARGUMENTS OR service_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "Unexpected service arguments in ${context}/${name}")
  endif()
  # Public primitive headers predate the context layout. Their include paths
  # and CTest selectors remain part of the installed kernel contract.
  set(header "${context}/${name}.hpp")
  set(suite "${context}")
  if(service_PRIMITIVE)
    set(header "${name}.hpp")
    set(suite kernel)
  endif()
  target_sources(proofline_kernel
    PRIVATE src/${context}/${name}.cpp ${service_SOURCES}
    PUBLIC FILE_SET HEADERS FILES include/proofline/${header} ${service_HEADERS})
  if(NOT service_NO_BINDING)
    list(APPEND bridges python/${context}/${name}.cpp)
    set(bridges "${bridges}" PARENT_SCOPE)
  endif()
  proofline_check(${context} ${suite} ${name})
endfunction()

macro(proofline_primitives context)
  foreach(primitive IN ITEMS ${ARGN})
    proofline_service(${context} ${primitive} PRIMITIVE)
  endforeach()
endmacro()

foreach(context IN ITEMS foundation semantics resources performance kernels transformation planning evidence application)
  include(src/${context}/components.cmake)
endforeach()
include(src/infrastructure/components.cmake)

if(PROOFLINE_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  # CMake packages provided by the caller take priority. A plain pip install
  # in the selected Python environment should also work with the dev preset.
  find_package(pybind11 3 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    find_package(pybind11 3 CONFIG REQUIRED HINTS "${pybind11_cmake_dir}")
  endif()
  pybind11_add_module(_native MODULE NO_EXTRAS python/module.cpp ${bridges})
  target_sources(_native PRIVATE
    python/application/source_ast.cpp
    python/application/source_exchange.cpp
    python/application/source_options.cpp
    python/application/source_physical.cpp
    python/application/source_report.cpp)
  include(python/registry.cmake)
  target_include_directories(_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" python)
  target_link_libraries(_native PRIVATE proofline::kernel)
  target_precompile_headers(_native PRIVATE <pybind11/pybind11.h> <pybind11/stl.h>)
  # Control peak memory usage on high-core-count wheel builders.
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS bridge_pool=6)
  set_target_properties(_native PROPERTIES
    CXX_EXTENSIONS OFF JOB_POOL_COMPILE bridge_pool VISIBILITY_INLINES_HIDDEN ON
  )
  if(MSVC)
    target_compile_options(_native PRIVATE /bigobj)
  endif()
  install(TARGETS _native LIBRARY DESTINATION proofline RUNTIME DESTINATION proofline)
endif()

if(NOT SKBUILD AND PROJECT_IS_TOP_LEVEL)
  include(GNUInstallDirs)
  install(TARGETS proofline_kernel proofline_engine EXPORT ProoflineTargets FILE_SET HEADERS)
  install(EXPORT ProoflineTargets FILE ProoflineConfig.cmake
          NAMESPACE proofline:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Proofline)
endif()
