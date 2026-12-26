#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LogicalResult.h"

mlir::LogicalResult lowerStraightLineKernel(mlir::LLVM::LLVMFuncOp function);
mlir::LogicalResult lowerThreadBlockKernel(mlir::LLVM::LLVMFuncOp function);
