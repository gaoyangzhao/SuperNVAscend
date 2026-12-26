#include "StraightLine.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace {
struct LoweredPointer {
  mlir::Value memref;
  mlir::Value offset;
};

class StraightLineLowering {
public:
  explicit StraightLineLowering(mlir::LLVM::LLVMFuncOp function)
      : function(function), builder(function), location(function.getLoc()),
        originalEntry(function.getBody().empty() ? nullptr
                                                 : &function.getBody().front()) {}

  mlir::LogicalResult run() {
    if (function.getBody().getBlocks().size() != 1 || originalEntry->empty())
      return function.emitError("straight-line lowering requires one basic block");
    llvm::SmallVector<mlir::Type> inputTypes;
    llvm::DenseMap<unsigned, mlir::Type> elementTypes;
    for (mlir::Operation &operation : *originalEntry) {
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

    for (mlir::BlockArgument argument : originalEntry->getArguments()) {
      mlir::Value replacement = entry->getArgument(argument.getArgNumber());
      if (mlir::isa<mlir::LLVM::LLVMPointerType>(argument.getType()))
        pointers[argument] = LoweredPointer{replacement, zero};
      else
        scalars[argument] = replacement;
    }

    for (mlir::Operation &operation : *originalEntry) {
      if (mlir::failed(lowerOperation(operation))) {
        lowered.erase();
        return mlir::failure();
      }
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
    return operation.emitError(message);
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
      result = integer
                   ? builder.create<mlir::arith::AddIOp>(location, left, right)
                             .getResult()
                   : builder.create<mlir::arith::AddFOp>(location, left, right)
                         .getResult();
    else if (mlir::isa<mlir::LLVM::SubOp, mlir::LLVM::FSubOp>(&operation))
      result = integer
                   ? builder.create<mlir::arith::SubIOp>(location, left, right)
                             .getResult()
                   : builder.create<mlir::arith::SubFOp>(location, left, right)
                         .getResult();
    else if (mlir::isa<mlir::LLVM::MulOp, mlir::LLVM::FMulOp>(&operation))
      result = integer
                   ? builder.create<mlir::arith::MulIOp>(location, left, right)
                             .getResult()
                   : builder.create<mlir::arith::MulFOp>(location, left, right)
                         .getResult();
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
    if (!input.getType().isSignlessInteger() ||
        !resultType.isSignlessInteger())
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
      if (address.getGlobalName() != "blockIdx")
        return fail(operation, "only the blockIdx placeholder global is supported");
      blockAddresses.insert(address.getResult());
      return mlir::success();
    }
    if (auto cast = mlir::dyn_cast<mlir::LLVM::AddrSpaceCastOp>(&operation)) {
      if (!blockAddresses.contains(cast.getOperand()))
        return fail(operation, "unsupported device pointer address-space cast");
      blockAddresses.insert(cast.getResult());
      return mlir::success();
    }
    if (auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(&operation)) {
      if (blockAddresses.contains(load.getOperand())) {
        if (!load.getType().isSignlessInteger(32))
          return fail(operation, "only blockIdx.x is supported");
        scalars[load.getResult()] = builder.create<mlir::arith::TruncIOp>(
            location, builder.getI32Type(), blockId);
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
    if (auto result = mlir::dyn_cast<mlir::LLVM::ReturnOp>(&operation)) {
      if (result.getNumOperands() != 0 ||
          result->getNextNode() != nullptr)
        return fail(operation, "only a final void return is supported");
      builder.create<mlir::func::ReturnOp>(location);
      return mlir::success();
    }
    return fail(operation, "unsupported straight-line LLVM instruction");
  }

  mlir::LLVM::LLVMFuncOp function;
  mlir::OpBuilder builder;
  mlir::Location location;
  mlir::Block *originalEntry;
  mlir::func::FuncOp lowered;
  mlir::Value zero;
  mlir::Value blockId;
  llvm::DenseMap<mlir::Value, mlir::Value> scalars;
  llvm::DenseMap<mlir::Value, LoweredPointer> pointers;
  llvm::DenseSet<mlir::Value> blockAddresses;
};
} // namespace

mlir::LogicalResult lowerStraightLineKernel(mlir::LLVM::LLVMFuncOp function) {
  return StraightLineLowering(function).run();
}
