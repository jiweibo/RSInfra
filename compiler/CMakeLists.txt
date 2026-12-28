cmake_minimum_required(VERSION 3.25...3.31)
project(RSI LANGUAGES CXX C)
find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_BINARY_DIR})
add_definitions(${LLVM_DEFINITIONS})
set(CMAKE_CXX_STANDARD 17)

set(LLVM_TARGET_DEFINITIONS RSI.td)
mlir_tablegen(RSIDialect.h.inc -gen-dialect-decls -dialect=rsi)
mlir_tablegen(RSIDialect.cpp.inc -gen-dialect-defs -dialect=rsi)
mlir_tablegen(RSITypes.h.inc -gen-typedef-decls)
mlir_tablegen(RSITypes.cpp.inc -gen-typedef-defs)
mlir_tablegen(RSIAttrs.h.inc -gen-attrdef-decls)
mlir_tablegen(RSIAttrs.cpp.inc -gen-attrdef-defs)
mlir_tablegen(RSIOps.h.inc -gen-op-decls)
mlir_tablegen(RSIOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(RSIIncGen)

add_executable(rsi-opt rsi-opt.cpp)
add_dependencies(rsi-opt RSIIncGen)
target_link_libraries(rsi-opt PRIVATE MLIROptLib MLIRFuncDialect MLIRArithDialect
  MLIRAffineDialect MLIRTensorDialect MLIRMemRefDialect MLIRMathDialect MLIRLinalgDialect MLIRSCFDialect
  MLIRSideEffectInterfaces MLIRTransforms)

enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME rsi-dialect COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test_dialect.py $<TARGET_FILE:rsi-opt>)
