#include "KernelABI.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <fstream>

namespace {
std::string scalarType(mlir::Type type) {
  if (type.isSignlessInteger()) {
    unsigned width = type.getIntOrFloatBitWidth();
    if (width == 1 || width == 8 || width == 16 || width == 32 || width == 64)
      return "i" + std::to_string(width);
  }
  if (type.isF32())
    return "f32";
  if (type.isF64())
    return "f64";
  return "";
}

std::string jsonString(llvm::StringRef value) {
  std::string result = "\"";
  for (unsigned char character : value) {
    switch (character) {
    case '\"':
      result += "\\\"";
      break;
    case '\\':
      result += "\\\\";
      break;
    case '\n':
      result += "\\n";
      break;
    case '\r':
      result += "\\r";
      break;
    case '\t':
      result += "\\t";
      break;
    default:
      if (character < 0x20) {
        const char *hex = "0123456789abcdef";
        result += "\\u00";
        result += hex[character >> 4];
        result += hex[character & 15];
      } else {
        result += static_cast<char>(character);
      }
    }
  }
  return result + "\"";
}
} // namespace

llvm::SmallVector<std::string> captureKernelAccesses(
    mlir::LLVM::LLVMFuncOp function) {
  llvm::SmallVector<std::string> accesses;
  if (function.getBody().empty())
    return accesses;
  for (mlir::BlockArgument argument : function.getBody().front().getArguments()) {
    unsigned index = argument.getArgNumber();
    if (!mlir::isa<mlir::LLVM::LLVMPointerType>(argument.getType())) {
      accesses.emplace_back();
    } else if (function.getArgAttr(index, "llvm.readonly")) {
      accesses.push_back("read_only");
    } else if (function.getArgAttr(index, "llvm.writeonly")) {
      accesses.push_back("write_only");
    } else {
      accesses.push_back("read_write");
    }
  }
  return accesses;
}

mlir::LogicalResult appendKernelABI(mlir::ModuleOp module, llvm::StringRef name,
                                    bool threadBlock,
                                    const llvm::SmallVector<std::string> &accesses,
                                    bool nativeGrid,
                                    llvm::SmallVectorImpl<KernelABI> &kernels) {
  auto function = module.lookupSymbol<mlir::func::FuncOp>(name);
  if (!function)
    return module.emitError("could not recover lowered kernel signature: " + name);
  auto inputs = function.getFunctionType().getInputs();
  if (inputs.size() < accesses.size())
    return function.emitError("lowered signature has fewer inputs than the original arguments");
  unsigned executionParameters = inputs.size() - accesses.size();
  bool hasGridSize = !nativeGrid && threadBlock && executionParameters == 3;
  bool has3D = threadBlock && (nativeGrid ? executionParameters == 7
                                          : executionParameters == 8);
  bool valid = nativeGrid
                   ? threadBlock && (executionParameters == 2 || has3D)
                   : executionParameters == (threadBlock ? 2u : 1u) ||
                         hasGridSize || has3D;
  if (!valid)
    return function.emitError("lowered signature does not match the original arguments");

  KernelABI kernel;
  kernel.name = name.str();
  kernel.execution = nativeGrid ? "native_thread_block"
                                : threadBlock ? "thread_block" : "straight_line";
  for (unsigned index = 0; index < inputs.size(); ++index) {
    KernelABIParameter parameter;
    mlir::Type type = inputs[index];
    if (index < accesses.size()) {
      parameter.name = "arg" + std::to_string(index);
      if (auto memref = mlir::dyn_cast<mlir::MemRefType>(type)) {
        if (memref.getRank() != 1 || !memref.isDynamicDim(0))
          return function.emitError("ABI export requires a dynamic one-dimensional memref");
        parameter.kind = "memref";
        parameter.type = scalarType(memref.getElementType());
        parameter.access = accesses[index];
      } else {
        parameter.kind = "scalar";
        parameter.type = scalarType(type);
      }
    } else {
      unsigned executionIndex = index - accesses.size();
      if (has3D && nativeGrid) {
        static const char *names[] = {"blockSize", "gridSize", "gridSizeY", "gridSizeZ",
                                      "blockSizeX", "blockSizeY", "blockSizeZ"};
        static const char *kinds[] = {"block_size", "grid_size", "grid_size_y", "grid_size_z",
                                      "block_size_x", "block_size_y", "block_size_z"};
        parameter.name = names[executionIndex];
        parameter.kind = kinds[executionIndex];
      } else if (has3D) {
        static const char *names[] = {"blockId", "blockSize", "gridSize", "gridSizeY",
                                      "gridSizeZ", "blockSizeX", "blockSizeY", "blockSizeZ"};
        static const char *kinds[] = {"block_id", "block_size", "grid_size", "grid_size_y",
                                      "grid_size_z", "block_size_x", "block_size_y", "block_size_z"};
        parameter.name = names[executionIndex];
        parameter.kind = kinds[executionIndex];
      } else if (nativeGrid) {
        parameter.name = executionIndex == 0 ? "blockSize" : "gridSize";
        parameter.kind = executionIndex == 0 ? "block_size" : "grid_size";
      } else if (threadBlock && executionIndex == 2) {
        parameter.name = "gridSize";
        parameter.kind = "grid_size";
      } else {
        bool blockSize = threadBlock && executionIndex == 1;
        parameter.name = blockSize ? "blockSize" : "blockId";
        parameter.kind = blockSize ? "block_size" : "block_id";
      }
      parameter.type = scalarType(type);
    }
    if (parameter.type.empty())
      return function.emitError("unsupported scalar type in ABI export");
    kernel.parameters.push_back(std::move(parameter));
  }
  kernels.push_back(std::move(kernel));
  return mlir::success();
}

mlir::LogicalResult writeKernelABIs(mlir::ModuleOp module, llvm::StringRef path,
                                    const llvm::SmallVectorImpl<KernelABI> &kernels) {
  std::ofstream output(path.str());
  if (!output)
    return module.emitError("cannot write ABI manifest: " + path);
  output << "{\n  \"format_version\": 1,\n  \"kernels\": [\n";
  for (size_t kernelIndex = 0; kernelIndex < kernels.size(); ++kernelIndex) {
    const KernelABI &kernel = kernels[kernelIndex];
    output << "    {\"name\": " << jsonString(kernel.name)
           << ", \"execution\": " << jsonString(kernel.execution)
           << ", \"parameters\": [\n";
    for (size_t parameterIndex = 0; parameterIndex < kernel.parameters.size();
         ++parameterIndex) {
      const KernelABIParameter &parameter = kernel.parameters[parameterIndex];
      output << "      {\"name\": " << jsonString(parameter.name)
             << ", \"kind\": " << jsonString(parameter.kind)
             << ", \"type\": " << jsonString(parameter.type);
      if (!parameter.access.empty())
        output << ", \"access\": " << jsonString(parameter.access);
      output << "}";
      if (parameterIndex + 1 != kernel.parameters.size())
        output << ",";
      output << "\n";
    }
    output << "    ]}";
    if (kernelIndex + 1 != kernels.size())
      output << ",";
    output << "\n";
  }
  output << "  ]\n}\n";
  output.close();
  if (!output)
    return module.emitError("failed to finish ABI manifest: " + path);
  return mlir::success();
}
