#include "StraightLine.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace {
struct LoweredPointer {
  mlir::Value memref;
  mlir::Value offset;
};

class KernelLowering {
public:
  KernelLowering(mlir::LLVM::LLVMFuncOp function, bool threadBlock)
      : function(function), builder(function), location(function.getLoc()),
        originalEntry(function.getBody().empty() ? nullptr
                                                 : &function.getBody().front()),
        threadBlock(threadBlock) {}

  mlir::LogicalResult run() {
    if (function.getBody().empty())
      return function.emitError("selected kernel requires a non-empty body");
    if (!threadBlock && function.getBody().getBlocks().size() != 1)
      return function.emitError("straight-line lowering requires one basic block");

    llvm::SmallVector<mlir::Type> inputTypes;
    llvm::DenseMap<unsigned, mlir::Type> elementTypes;
    for (mlir::Block &block : function.getBody()) {
      for (mlir::Operation &operation : block) {
        auto gep = mlir::dyn_cast<mlir::LLVM::GEPOp>(&operation);
        if (!gep)
          continue;
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(gep.getOperand(0));
        if (!argument || argument.getOwner() != originalEntry)
          continue;
        if (!mlir::isa<mlir::LLVM::LLVMPointerType>(argument.getType()))
          return gep.emitError("GEP base is not a direct pointer parameter");
        if (gep.getNumOperands() != 2)
          return gep.emitError("only one-dimensional dynamic GEPs are supported");
        mlir::Type elementType = gep.getElemType();
        if (!isScalar(elementType))
          return gep.emitError("unsupported GEP element type");
        auto existing = elementTypes.find(argument.getArgNumber());
        if (existing != elementTypes.end() && existing->second != elementType)
          return gep.emitError("a pointer parameter uses multiple element types");
        elementTypes[argument.getArgNumber()] = elementType;
      }
    }

    for (mlir::BlockArgument argument : originalEntry->getArguments()) {
      mlir::Type type = argument.getType();
      if (mlir::isa<mlir::LLVM::LLVMPointerType>(type)) {
        auto element = elementTypes.find(argument.getArgNumber());
        if (element == elementTypes.end())
          return function.emitError("pointer parameter has no typed GEP access");
        inputTypes.push_back(mlir::MemRefType::get(
            mlir::ShapedType::kDynamic, element->second, nullptr, gm()));
      } else if (isScalar(type)) {
        inputTypes.push_back(type);
      } else {
        return function.emitError("unsupported direct kernel parameter type");
      }
    }
    inputTypes.push_back(builder.getI64Type());
    if (threadBlock)
      inputTypes.push_back(builder.getI64Type());

    lowered = builder.create<mlir::func::FuncOp>(
        location, function.getName(),
        builder.getFunctionType(inputTypes, mlir::TypeRange{}));
    lowered->setAttr("hacc.entry", builder.getUnitAttr());
    lowered->setAttr("hacc.function_kind",
                     mlir::parseAttribute("#hacc.function_kind<DEVICE>",
                                          function.getContext()));
    mlir::Block *entry = lowered.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    zero = builder.create<mlir::arith::ConstantIndexOp>(location, 0);
    blockId = entry->getArgument(originalEntry->getNumArguments());
    if (threadBlock)
      blockSize = entry->getArgument(originalEntry->getNumArguments() + 1);

    for (mlir::BlockArgument argument : originalEntry->getArguments()) {
      mlir::Value replacement = entry->getArgument(argument.getArgNumber());
      if (mlir::isa<mlir::LLVM::LLVMPointerType>(argument.getType()))
        pointers[argument] = LoweredPointer{replacement, zero};
      else
        scalars[argument] = replacement;
    }

    mlir::Block *bodyEntry = entry;
    bodyRegion = &lowered.getBody();
    if (threadBlock) {
      auto one = builder.create<mlir::arith::ConstantIndexOp>(location, 1);
      auto bound = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getIndexType(), blockSize);
      threadLoop = builder.create<mlir::scf::ForOp>(location, zero, bound, one);
      if (mlir::Operation *terminator = threadLoop.getBody()->getTerminator())
        terminator->erase();
      builder.setInsertionPointToStart(threadLoop.getBody());
      threadId = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getI64Type(), threadLoop.getBody()->getArgument(0));
      auto execution = builder.create<mlir::scf::ExecuteRegionOp>(
          location, mlir::TypeRange{});
      bodyRegion = &execution.getRegion();
      bodyEntry = builder.createBlock(bodyRegion);
    }
    blocks[originalEntry] = bodyEntry;
    if (mlir::failed(createMappedBlocks())) {
      lowered.erase();
      return mlir::failure();
    }

    for (mlir::Block &originalBlock : function.getBody()) {
      builder.setInsertionPointToEnd(blocks[&originalBlock]);
      for (mlir::Operation &operation : originalBlock) {
        if (mlir::failed(lowerOperation(operation))) {
          lowered.erase();
          return mlir::failure();
        }
      }
    }
    if (threadBlock) {
      builder.setInsertionPointToStart(returnBlock);
      builder.create<mlir::scf::YieldOp>(location);
      builder.setInsertionPointToEnd(threadLoop.getBody());
      builder.create<mlir::scf::YieldOp>(location);
      builder.setInsertionPointAfter(threadLoop);
      builder.create<mlir::func::ReturnOp>(location);
    }
    function.erase();
    return mlir::success();
  }

private:
  static bool isScalar(mlir::Type type) {
    return type.isSignlessInteger() || type.isF32() || type.isF64();
  }

  mlir::Attribute gm() {
    return mlir::parseAttribute("#hivm.address_space<gm>",
                                function.getContext());
  }

  mlir::LogicalResult fail(mlir::Operation &operation,
                           const llvm::Twine &message) {
    return operation.emitError("kernel ") << function.getName() << ": " << message;
  }

  mlir::LogicalResult createMappedBlocks() {
    for (mlir::Block &originalBlock : function.getBody()) {
      if (&originalBlock == originalEntry)
        continue;
      llvm::SmallVector<mlir::Type> types;
      llvm::SmallVector<mlir::Location> locations;
      for (mlir::BlockArgument argument : originalBlock.getArguments()) {
        if (!isScalar(argument.getType()))
          return function.emitError("only scalar CFG block arguments are supported");
        types.push_back(argument.getType());
        locations.push_back(argument.getLoc());
      }
      mlir::Block *mapped = builder.createBlock(bodyRegion, bodyRegion->end(), types, locations);
      for (mlir::BlockArgument argument : originalBlock.getArguments())
        scalars[argument] = mapped->getArgument(argument.getArgNumber());
      blocks[&originalBlock] = mapped;
    }
    if (threadBlock) {
      returnBlock = builder.createBlock(bodyRegion, bodyRegion->end());
    }
    return mlir::success();
  }

  mlir::LogicalResult scalar(mlir::Value original, mlir::Value &result,
                             mlir::Operation &operation) {
    auto found = scalars.find(original);
    if (found == scalars.end())
      return fail(operation, "unsupported or unavailable scalar operand");
    result = found->second;
    return mlir::success();
  }

  mlir::LogicalResult pointer(mlir::Value original, LoweredPointer &result,
                              mlir::Operation &operation) {
    auto found = pointers.find(original);
    if (found == pointers.end())
      return fail(operation, "unsupported pointer operand or address space");
    result = found->second;
    return mlir::success();
  }

  mlir::LogicalResult index(mlir::Value original, mlir::Value &result,
                            mlir::Operation &operation) {
    mlir::Value value;
    if (mlir::failed(scalar(original, value, operation)))
      return mlir::failure();
    if (!value.getType().isSignlessInteger(64))
      return fail(operation, "memory indices must have i64 type");
    result = builder.create<mlir::arith::IndexCastOp>(
        location, builder.getIndexType(), value);
    return mlir::success();
  }

  mlir::LogicalResult binary(mlir::Operation &operation) {
    mlir::Value left;
    mlir::Value right;
    if (mlir::failed(scalar(operation.getOperand(0), left, operation)) ||
        mlir::failed(scalar(operation.getOperand(1), right, operation)))
      return mlir::failure();
    mlir::Type resultType = operation.getResult(0).getType();
    if (left.getType() != right.getType() || resultType != left.getType())
      return fail(operation, "binary operands and result must have matching types");
    bool integer = resultType.isSignlessInteger();
    bool floating = resultType.isF32() || resultType.isF64();
    if (!integer && !floating)
      return fail(operation, "unsupported binary result type");
    mlir::Value result;
    if (mlir::isa<mlir::LLVM::AddOp, mlir::LLVM::FAddOp>(&operation))
      result = integer ? builder.create<mlir::arith::AddIOp>(location, left, right).getResult()
                       : builder.create<mlir::arith::AddFOp>(location, left, right).getResult();
    else if (mlir::isa<mlir::LLVM::SubOp, mlir::LLVM::FSubOp>(&operation))
      result = integer ? builder.create<mlir::arith::SubIOp>(location, left, right).getResult()
                       : builder.create<mlir::arith::SubFOp>(location, left, right).getResult();
    else if (mlir::isa<mlir::LLVM::MulOp, mlir::LLVM::FMulOp>(&operation))
      result = integer ? builder.create<mlir::arith::MulIOp>(location, left, right).getResult()
                       : builder.create<mlir::arith::MulFOp>(location, left, right).getResult();
    else if (integer && mlir::isa<mlir::LLVM::AndOp>(&operation))
      result = builder.create<mlir::arith::AndIOp>(location, left, right);
    else if (integer && mlir::isa<mlir::LLVM::OrOp>(&operation))
      result = builder.create<mlir::arith::OrIOp>(location, left, right);
    else if (integer && mlir::isa<mlir::LLVM::XOrOp>(&operation))
      result = builder.create<mlir::arith::XOrIOp>(location, left, right);
    else if (integer && mlir::isa<mlir::LLVM::ShlOp>(&operation))
      result = builder.create<mlir::arith::ShLIOp>(location, left, right);
    else
      return fail(operation, "unsupported binary operation for this type");
    scalars[operation.getResult(0)] = result;
    return mlir::success();
  }

  mlir::LogicalResult cast(mlir::Operation &operation) {
    mlir::Value input;
    if (mlir::failed(scalar(operation.getOperand(0), input, operation)))
      return mlir::failure();
    mlir::Type resultType = operation.getResult(0).getType();
    if (!input.getType().isSignlessInteger() || !resultType.isSignlessInteger())
      return fail(operation, "only integer casts are supported");
    mlir::Value result;
    if (mlir::isa<mlir::LLVM::ZExtOp>(&operation))
      result = builder.create<mlir::arith::ExtUIOp>(location, resultType, input);
    else if (mlir::isa<mlir::LLVM::SExtOp>(&operation))
      result = builder.create<mlir::arith::ExtSIOp>(location, resultType, input);
    else if (mlir::isa<mlir::LLVM::TruncOp>(&operation))
      result = builder.create<mlir::arith::TruncIOp>(location, resultType, input);
    else
      return fail(operation, "unsupported cast");
    scalars[operation.getResult(0)] = result;
    return mlir::success();
  }

  mlir::LogicalResult compare(mlir::LLVM::ICmpOp comparison) {
    mlir::Value left;
    mlir::Value right;
    if (mlir::failed(scalar(comparison.getOperand(0), left, *comparison)) ||
        mlir::failed(scalar(comparison.getOperand(1), right, *comparison)))
      return mlir::failure();
    if (!left.getType().isSignlessInteger() || left.getType() != right.getType())
      return fail(*comparison, "integer comparison operands must have matching types");
    mlir::arith::CmpIPredicate predicate;
    switch (comparison.getPredicate()) {
    case mlir::LLVM::ICmpPredicate::eq:
      predicate = mlir::arith::CmpIPredicate::eq;
      break;
    case mlir::LLVM::ICmpPredicate::ne:
      predicate = mlir::arith::CmpIPredicate::ne;
      break;
    case mlir::LLVM::ICmpPredicate::slt:
      predicate = mlir::arith::CmpIPredicate::slt;
      break;
    case mlir::LLVM::ICmpPredicate::sle:
      predicate = mlir::arith::CmpIPredicate::sle;
      break;
    case mlir::LLVM::ICmpPredicate::sgt:
      predicate = mlir::arith::CmpIPredicate::sgt;
      break;
    case mlir::LLVM::ICmpPredicate::sge:
      predicate = mlir::arith::CmpIPredicate::sge;
      break;
    case mlir::LLVM::ICmpPredicate::ult:
      predicate = mlir::arith::CmpIPredicate::ult;
      break;
    case mlir::LLVM::ICmpPredicate::ule:
      predicate = mlir::arith::CmpIPredicate::ule;
      break;
    case mlir::LLVM::ICmpPredicate::ugt:
      predicate = mlir::arith::CmpIPredicate::ugt;
      break;
    case mlir::LLVM::ICmpPredicate::uge:
      predicate = mlir::arith::CmpIPredicate::uge;
      break;
    default:
      return fail(*comparison, "unsupported integer comparison predicate");
    }
    scalars[comparison.getResult()] =
        builder.create<mlir::arith::CmpIOp>(location, predicate, left, right);
    return mlir::success();
  }

  template <typename Operands>
  mlir::LogicalResult branchOperands(Operands operands, mlir::Operation &operation,
                                     llvm::SmallVector<mlir::Value> &mapped) {
    for (mlir::Value operand : operands) {
      mlir::Value value;
      if (mlir::failed(scalar(operand, value, operation)))
        return mlir::failure();
      mapped.push_back(value);
    }
    return mlir::success();
  }

  mlir::LogicalResult branch(mlir::LLVM::BrOp original) {
    if (original->getNextNode())
      return fail(*original, "branch must terminate its basic block");
    llvm::SmallVector<mlir::Value> operands;
    if (mlir::failed(branchOperands(original.getDestOperands(), *original, operands)))
      return mlir::failure();
    builder.create<mlir::cf::BranchOp>(location, blocks[original.getDest()], operands);
    return mlir::success();
  }

  mlir::LogicalResult branch(mlir::LLVM::CondBrOp original) {
    if (original->getNextNode())
      return fail(*original, "conditional branch must terminate its basic block");
    mlir::Value condition;
    llvm::SmallVector<mlir::Value> trueOperands;
    llvm::SmallVector<mlir::Value> falseOperands;
    if (mlir::failed(scalar(original.getOperand(0), condition, *original)) ||
        !condition.getType().isSignlessInteger(1) ||
        mlir::failed(branchOperands(original.getTrueDestOperands(), *original, trueOperands)) ||
        mlir::failed(branchOperands(original.getFalseDestOperands(), *original, falseOperands)))
      return fail(*original, "unsupported conditional branch");
    builder.create<mlir::cf::CondBranchOp>(
        location, condition, blocks[original.getTrueDest()], trueOperands,
        blocks[original.getFalseDest()], falseOperands);
    return mlir::success();
  }

  mlir::LogicalResult lowerOperation(mlir::Operation &operation) {
    if (auto constant = mlir::dyn_cast<mlir::LLVM::ConstantOp>(&operation)) {
      if (!isScalar(constant.getType()))
        return fail(operation, "only integer and floating-point constants are supported");
      auto value = mlir::dyn_cast<mlir::TypedAttr>(constant.getValue());
      if (!value)
        return fail(operation, "constant has no typed value");
      scalars[constant.getResult()] =
          builder.create<mlir::arith::ConstantOp>(location, value);
      return mlir::success();
    }
    if (auto address = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(&operation)) {
      llvm::StringRef name = address.getGlobalName();
      if (name != "blockIdx" && name != "blockDim" && name != "threadIdx")
        return fail(operation, "unsupported placeholder global");
      builtinAddresses[address.getResult()] = name;
      return mlir::success();
    }
    if (auto cast = mlir::dyn_cast<mlir::LLVM::AddrSpaceCastOp>(&operation)) {
      auto found = builtinAddresses.find(cast.getOperand());
      if (found == builtinAddresses.end())
        return fail(operation, "unsupported device pointer address-space cast");
      builtinAddresses[cast.getResult()] = found->second;
      return mlir::success();
    }
    if (auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(&operation)) {
      auto builtin = builtinAddresses.find(load.getOperand());
      if (builtin != builtinAddresses.end()) {
        if (!load.getType().isSignlessInteger(32))
          return fail(operation, "only the x dimension is supported");
        mlir::Value source = builtin->second == "blockIdx" ? blockId : blockSize;
        if (builtin->second == "threadIdx") {
          if (!threadBlock)
            return fail(operation, "threadIdx requires the thread-block execution mode");
          source = threadId;
        }
        if (!source)
          return fail(operation, "blockDim requires the thread-block execution mode");
        scalars[load.getResult()] = builder.create<mlir::arith::TruncIOp>(
            location, builder.getI32Type(), source);
        return mlir::success();
      }
      LoweredPointer address;
      if (mlir::failed(pointer(load.getOperand(), address, operation)))
        return mlir::failure();
      auto memrefType = mlir::cast<mlir::MemRefType>(address.memref.getType());
      if (load.getType() != memrefType.getElementType())
        return fail(operation, "load type differs from the pointer element type");
      auto value = builder.create<mlir::memref::LoadOp>(
          location, address.memref, mlir::ValueRange{address.offset});
      if (load.getVolatile_())
        value->setAttr("disableDCache", builder.getI32IntegerAttr(0));
      scalars[load.getResult()] = value;
      return mlir::success();
    }
    if (auto gep = mlir::dyn_cast<mlir::LLVM::GEPOp>(&operation)) {
      LoweredPointer base;
      mlir::Value offset;
      if (gep.getNumOperands() != 2 ||
          mlir::failed(pointer(gep.getOperand(0), base, operation)) ||
          mlir::failed(index(gep.getOperand(1), offset, operation)))
        return fail(operation, "unsupported GEP or missing operand");
      auto next = builder.create<mlir::arith::AddIOp>(location, base.offset, offset);
      pointers[gep.getResult()] = LoweredPointer{base.memref, next};
      return mlir::success();
    }
    if (auto store = mlir::dyn_cast<mlir::LLVM::StoreOp>(&operation)) {
      LoweredPointer address;
      mlir::Value value;
      if (mlir::failed(pointer(store.getOperand(1), address, operation)) ||
          mlir::failed(scalar(store.getOperand(0), value, operation)))
        return mlir::failure();
      auto memrefType = mlir::cast<mlir::MemRefType>(address.memref.getType());
      if (value.getType() != memrefType.getElementType())
        return fail(operation, "store type differs from the pointer element type");
      auto loweredStore = builder.create<mlir::memref::StoreOp>(
          location, value, address.memref, mlir::ValueRange{address.offset});
      if (store.getVolatile_())
        loweredStore->setAttr("disableDCache", builder.getI32IntegerAttr(0));
      return mlir::success();
    }
    if (mlir::isa<mlir::LLVM::AddOp, mlir::LLVM::SubOp, mlir::LLVM::MulOp,
                  mlir::LLVM::FAddOp, mlir::LLVM::FSubOp, mlir::LLVM::FMulOp,
                  mlir::LLVM::AndOp, mlir::LLVM::OrOp, mlir::LLVM::XOrOp,
                  mlir::LLVM::ShlOp>(&operation))
      return binary(operation);
    if (mlir::isa<mlir::LLVM::ZExtOp, mlir::LLVM::SExtOp,
                  mlir::LLVM::TruncOp>(&operation))
      return cast(operation);
    if (auto comparison = mlir::dyn_cast<mlir::LLVM::ICmpOp>(&operation))
      return compare(comparison);
    if (mlir::isa<mlir::LLVM::SelectOp>(&operation)) {
      mlir::Value condition;
      mlir::Value whenTrue;
      mlir::Value whenFalse;
      if (mlir::failed(scalar(operation.getOperand(0), condition, operation)) ||
          mlir::failed(scalar(operation.getOperand(1), whenTrue, operation)) ||
          mlir::failed(scalar(operation.getOperand(2), whenFalse, operation)) ||
          !condition.getType().isSignlessInteger(1) ||
          whenTrue.getType() != whenFalse.getType())
        return fail(operation, "unsupported scalar select");
      scalars[operation.getResult(0)] = builder.create<mlir::arith::SelectOp>(
          location, condition, whenTrue, whenFalse);
      return mlir::success();
    }
    if (auto original = mlir::dyn_cast<mlir::LLVM::BrOp>(&operation))
      return branch(original);
    if (auto original = mlir::dyn_cast<mlir::LLVM::CondBrOp>(&operation))
      return branch(original);
    if (auto result = mlir::dyn_cast<mlir::LLVM::ReturnOp>(&operation)) {
      if (result.getNumOperands() != 0 || result->getNextNode() != nullptr)
        return fail(operation, "only a final void return is supported");
      if (threadBlock)
        builder.create<mlir::cf::BranchOp>(location, returnBlock);
      else
        builder.create<mlir::func::ReturnOp>(location);
      return mlir::success();
    }
    return fail(operation, "unsupported LLVM kernel instruction");
  }

  mlir::LLVM::LLVMFuncOp function;
  mlir::OpBuilder builder;
  mlir::Location location;
  mlir::Block *originalEntry;
  bool threadBlock;
  mlir::func::FuncOp lowered;
  mlir::scf::ForOp threadLoop;
  mlir::Block *returnBlock = nullptr;
  mlir::Region *bodyRegion = nullptr;
  mlir::Value zero;
  mlir::Value blockId;
  mlir::Value blockSize;
  mlir::Value threadId;
  llvm::DenseMap<mlir::Value, mlir::Value> scalars;
  llvm::DenseMap<mlir::Value, LoweredPointer> pointers;
  llvm::DenseMap<mlir::Value, llvm::StringRef> builtinAddresses;
  llvm::DenseMap<mlir::Block *, mlir::Block *> blocks;
};
} // namespace

mlir::LogicalResult lowerStraightLineKernel(mlir::LLVM::LLVMFuncOp function) {
  return KernelLowering(function, false).run();
}

mlir::LogicalResult lowerThreadBlockKernel(mlir::LLVM::LLVMFuncOp function) {
  return KernelLowering(function, true).run();
}
