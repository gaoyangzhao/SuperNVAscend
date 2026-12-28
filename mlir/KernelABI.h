#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/SmallVector.h"
#include <string>

struct KernelABIParameter {
  std::string name;
  std::string kind;
  std::string type;
  std::string access;
};

struct KernelABI {
  std::string name;
  std::string execution;
  llvm::SmallVector<KernelABIParameter> parameters;
};

llvm::SmallVector<std::string> captureKernelAccesses(
    mlir::LLVM::LLVMFuncOp function);
mlir::LogicalResult appendKernelABI(mlir::ModuleOp module, llvm::StringRef name,
                                    bool threadBlock,
                                    const llvm::SmallVector<std::string> &accesses,
                                    bool nativeGrid,
                                    llvm::SmallVectorImpl<KernelABI> &kernels);
mlir::LogicalResult writeKernelABIs(mlir::ModuleOp module, llvm::StringRef path,
                                    const llvm::SmallVectorImpl<KernelABI> &kernels);
