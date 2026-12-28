#include "ExplicitBlock.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/AsmParser/AsmParser.h"

bool matchExplicitBlockAdd(mlir::LLVM::LLVMFuncOp function) {
  if (function.getBody().getBlocks().size() != 1)
    return false;
  llvm::SmallVector<mlir::Operation *> operations;
  for (mlir::Operation &operation : function.getBody().front())
    operations.push_back(&operation);
  if (operations.size() != 12)
    return false;

  auto blockAddress = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(operations[0]);
  auto addressCast = mlir::dyn_cast<mlir::LLVM::AddrSpaceCastOp>(operations[1]);
  auto blockLoad = mlir::dyn_cast<mlir::LLVM::LoadOp>(operations[2]);
  auto blockIndex = mlir::dyn_cast<mlir::LLVM::ZExtOp>(operations[3]);
  auto addressA = mlir::dyn_cast<mlir::LLVM::GEPOp>(operations[4]);
  auto loadA = mlir::dyn_cast<mlir::LLVM::LoadOp>(operations[5]);
  auto addressB = mlir::dyn_cast<mlir::LLVM::GEPOp>(operations[6]);
  auto loadB = mlir::dyn_cast<mlir::LLVM::LoadOp>(operations[7]);
  auto add = mlir::dyn_cast<mlir::LLVM::AddOp>(operations[8]);
  auto outputAddress = mlir::dyn_cast<mlir::LLVM::GEPOp>(operations[9]);
  auto store = mlir::dyn_cast<mlir::LLVM::StoreOp>(operations[10]);
  if (!blockAddress || !addressCast || !blockLoad || !blockIndex ||
      !addressA || !loadA || !addressB || !loadB || !add || !outputAddress ||
      !store || !mlir::isa<mlir::LLVM::ReturnOp>(operations[11]))
    return false;
  if (blockAddress.getGlobalName() != "blockIdx" ||
      blockLoad.getOperand() != addressCast.getResult() ||
      blockIndex.getOperand() != blockLoad.getResult())
    return false;
  if (addressA.getOperand(0) != function.getBody().front().getArgument(0) ||
      addressA.getOperand(1) != blockIndex.getResult() ||
      loadA.getOperand() != addressA.getResult() ||
      addressB.getOperand(0) != function.getBody().front().getArgument(1) ||
      addressB.getOperand(1) != blockIndex.getResult() ||
      loadB.getOperand() != addressB.getResult())
    return false;
  bool addMatches =
      (add.getOperand(0) == loadA.getResult() &&
       add.getOperand(1) == loadB.getResult()) ||
      (add.getOperand(0) == loadB.getResult() &&
       add.getOperand(1) == loadA.getResult());
  if (!addMatches || store.getOperand(0) != add.getResult() ||
      store.getOperand(1) != outputAddress.getResult() ||
      outputAddress.getOperand(0) != function.getBody().front().getArgument(2) ||
      outputAddress.getOperand(1) != blockIndex.getResult())
    return false;
  return true;
}

void emitExplicitBlockAdd(mlir::LLVM::LLVMFuncOp function) {
  mlir::OpBuilder builder(function);
  auto location = function.getLoc();
  auto *context = function.getContext();
  auto gm = mlir::parseAttribute("#hivm.address_space<gm>", context);
  auto inputType = mlir::MemRefType::get(mlir::ShapedType::kDynamic,
                                         builder.getI64Type(), nullptr, gm);
  auto outputType = mlir::MemRefType::get(mlir::ShapedType::kDynamic,
                                          builder.getI64Type(), nullptr, gm);
  llvm::SmallVector<mlir::Type> inputs{inputType, inputType, outputType,
                                       builder.getI64Type()};
  auto lowered = builder.create<mlir::func::FuncOp>(
      location, function.getName(),
      builder.getFunctionType(inputs, mlir::TypeRange{}));
  lowered->setAttr("hacc.entry", builder.getUnitAttr());
  lowered->setAttr("hacc.function_kind",
                   mlir::parseAttribute("#hacc.function_kind<DEVICE>", context));

  auto *entry = lowered.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  auto blockIndex = builder.create<mlir::arith::IndexCastOp>(
      location, builder.getIndexType(), entry->getArgument(3));
  auto a = builder.create<mlir::memref::LoadOp>(
      location, entry->getArgument(0), mlir::ValueRange{blockIndex});
  auto b = builder.create<mlir::memref::LoadOp>(
      location, entry->getArgument(1), mlir::ValueRange{blockIndex});
  auto sum = builder.create<mlir::arith::AddIOp>(location, a, b);
  builder.create<mlir::memref::StoreOp>(
      location, sum, entry->getArgument(2), mlir::ValueRange{blockIndex});
  builder.create<mlir::func::ReturnOp>(location);
  function.erase();
}

mlir::LogicalResult removeBuiltinGlobals(mlir::ModuleOp module) {
  bool used = false;
  bool sharedUsed = false;
  module.walk([&](mlir::LLVM::AddressOfOp address) {
    llvm::StringRef name = address.getGlobalName();
    if (name == "blockIdx" || name == "blockDim" || name == "threadIdx" ||
        name == "gridDim")
      used = true;
    else
      sharedUsed = true;
  });
  if (used)
    return module.emitError("CUDA index placeholder remains used by an unlowered function");
  if (sharedUsed)
    return module.emitError("shared global remains used by an unlowered function");
  auto *body = module.getBody();
  for (auto iterator = body->begin(); iterator != body->end();) {
    mlir::Operation *operation = &*iterator++;
    auto global = mlir::dyn_cast<mlir::LLVM::GlobalOp>(operation);
    if (global) {
      llvm::StringRef name = global.getName();
      if (name == "blockIdx" || name == "blockDim" || name == "threadIdx" ||
          name == "gridDim" || mlir::isa<mlir::LLVM::LLVMArrayType>(global.getType()))
        global.erase();
      continue;
    }
    auto function = mlir::dyn_cast<mlir::LLVM::LLVMFuncOp>(operation);
    if (function && function.getName() == "SuperCudaSyncThreads" &&
        function.getBody().empty())
      function.erase();
  }
  return mlir::success();
}
