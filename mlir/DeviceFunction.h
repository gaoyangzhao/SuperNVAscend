#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LogicalResult.h"

mlir::LogicalResult lowerScalarDeviceFunction(mlir::LLVM::LLVMFuncOp function);
