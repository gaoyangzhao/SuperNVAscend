#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

bool matchExplicitBlockAdd(mlir::LLVM::LLVMFuncOp function);
void emitExplicitBlockAdd(mlir::LLVM::LLVMFuncOp function);
mlir::LogicalResult removeBlockIdxGlobal(mlir::ModuleOp module);
