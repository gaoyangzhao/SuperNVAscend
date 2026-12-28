#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LogicalResult.h"

mlir::LogicalResult lowerStraightLineKernel(mlir::LLVM::LLVMFuncOp function,
                                             bool nativeDeviceCalls = false);
mlir::LogicalResult lowerThreadBlockKernel(mlir::LLVM::LLVMFuncOp function,
                                            bool nativeDeviceCalls = false,
                                            bool threeD = false,
                                            bool nativeGrid = false);
