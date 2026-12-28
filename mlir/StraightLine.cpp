#include "StraightLine.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

class KernelLowering {
public:
  KernelLowering(mlir::LLVM::LLVMFuncOp function, bool threadBlock,
                 bool nativeDeviceCalls = false, bool threeD = false,
                 bool nativeGrid = false)
      : function(function), builder(function), location(function.getLoc()),
        originalEntry(function.getBody().empty() ? nullptr
                                                 : &function.getBody().front()),
        threadBlock(threadBlock), nativeDeviceCalls(nativeDeviceCalls),
        threeD(threeD), nativeGrid(nativeGrid) {}

  mlir::LogicalResult run() {
    if (function.getBody().empty())
      return function.emitError("selected kernel requires a non-empty body");
    if (!threadBlock && function.getBody().getBlocks().size() != 1)
      return function.emitError("straight-line lowering requires one basic block");
    for (mlir::Block &block : function.getBody()) {
      for (mlir::Operation &operation : block) {
        auto address = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(&operation);
        if (address && address.getGlobalName() == "gridDim")
          usesGridDim = true;
      }
    }
    if (usesGridDim && !threadBlock)
      return function.emitError("gridDim requires the thread-block execution mode");
    if (threeD && !threadBlock)
      return function.emitError("three-dimensional lowering requires thread-block mode");
    if (nativeGrid && !threadBlock)
      return function.emitError("native-grid lowering requires thread-block mode");
    for (mlir::Block &block : function.getBody()) {
      for (mlir::Operation &operation : block) {
        auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(&operation);
        if (!call || call.getCallee() != llvm::StringRef("SuperCudaSyncThreads"))
          continue;
        if (cooperative)
          return call.emitError("only one uniform block barrier is supported");
        cooperative = true;
        barrierOperation = &operation;
      }
    }
    if (cooperative && (!threadBlock || function.getBody().getBlocks().size() != 1 ||
                        nativeDeviceCalls))
      return function.emitError(
          "block barriers require single-block thread-block lowering without native device calls");
    if (cooperative && mlir::failed(validateCooperativeBarrier()))
      return mlir::failure();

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
    if (!nativeGrid)
      inputTypes.push_back(builder.getI64Type());
    if (threadBlock)
      inputTypes.push_back(builder.getI64Type());
    if (threeD) {
      for (unsigned index = 0; index < 6; ++index)
        inputTypes.push_back(builder.getI64Type());
    } else if (nativeGrid || usesGridDim) {
      inputTypes.push_back(builder.getI64Type());
    }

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
    unsigned executionIndex = originalEntry->getNumArguments();
    if (!nativeGrid)
      blockId = entry->getArgument(executionIndex++);
    if (threadBlock)
      blockSize = entry->getArgument(executionIndex++);
    if (threeD) {
      gridSize = entry->getArgument(executionIndex++);
      gridSizeY = entry->getArgument(executionIndex++);
      gridSizeZ = entry->getArgument(executionIndex++);
      blockSizeX = entry->getArgument(executionIndex++);
      blockSizeY = entry->getArgument(executionIndex++);
      blockSizeZ = entry->getArgument(executionIndex++);
    } else if (nativeGrid || usesGridDim) {
      gridSize = entry->getArgument(executionIndex++);
    }

    for (mlir::BlockArgument argument : originalEntry->getArguments()) {
      mlir::Value replacement = entry->getArgument(argument.getArgNumber());
      if (mlir::isa<mlir::LLVM::LLVMPointerType>(argument.getType()))
        pointers[argument] = LoweredPointer{replacement, zero};
      else
        scalars[argument] = replacement;
    }

    mlir::Block *bodyEntry = entry;
    bodyRegion = &lowered.getBody();
    if (nativeGrid) {
      auto intrinsic = [&](llvm::StringRef name) {
        mlir::OperationState state(location, name);
        state.addTypes(builder.getI64Type());
        return builder.create(state)->getResult(0);
      };
      mlir::Value worker = intrinsic("hivm.hir.get_block_idx");
      mlir::Value workers = intrinsic("hivm.hir.get_block_num");
      auto lower = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getIndexType(), worker);
      mlir::Value nativeGridSize = gridSize;
      if (threeD) {
        auto xy = builder.create<mlir::arith::MulIOp>(location, gridSize, gridSizeY);
        nativeGridSize = builder.create<mlir::arith::MulIOp>(location, xy, gridSizeZ);
      }
      auto upper = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getIndexType(), nativeGridSize);
      auto step = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getIndexType(), workers);
      blockLoop = builder.create<mlir::scf::ForOp>(location, lower, upper, step);
      builder.setInsertionPointToStart(blockLoop.getBody());
      blockId = builder.create<mlir::arith::IndexCastOp>(
          location, builder.getI64Type(), blockLoop.getInductionVar());
    }
    if (mlir::failed(allocateSharedGlobals())) {
      lowered.erase();
      return mlir::failure();
    }
    if (cooperative)
      return lowerCooperativeBody();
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
      builder.setInsertionPointAfter(nativeGrid ? blockLoop : threadLoop);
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

  mlir::Attribute ub() {
    return mlir::parseAttribute("#hivm.address_space<ub>",
                                function.getContext());
  }

  bool isBuiltinPointer(mlir::Value value) const {
    mlir::Operation *definition = value.getDefiningOp();
    if (auto address = mlir::dyn_cast_or_null<mlir::LLVM::AddressOfOp>(definition)) {
      llvm::StringRef name = address.getGlobalName();
      return name == "blockIdx" || name == "blockDim" || name == "threadIdx" ||
             name == "gridDim";
    }
    if (auto cast = mlir::dyn_cast_or_null<mlir::LLVM::AddrSpaceCastOp>(definition))
      return isBuiltinPointer(cast.getOperand());
    if (auto gep = mlir::dyn_cast_or_null<mlir::LLVM::GEPOp>(definition))
      return isBuiltinPointer(gep.getOperand(0));
    return false;
  }

  mlir::LogicalResult validateCooperativeBarrier() {
    llvm::DenseSet<mlir::Value> unsafe;
    bool afterBarrier = false;
    for (mlir::Operation &operation : originalEntry->getOperations()) {
      if (&operation == barrierOperation) {
        afterBarrier = true;
        continue;
      }
      if (auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(&operation)) {
        if (load.getVolatile_())
          return load.emitError("volatile loads across phased block barriers are unsupported");
        if (!afterBarrier && !isBuiltinPointer(load.getOperand()))
          unsafe.insert(load.getResult());
      }
      if (afterBarrier) {
        for (mlir::Value operand : operation.getOperands()) {
          if (unsafe.contains(operand))
            return operation.emitError(
                "a pre-barrier memory value cannot be preserved by recomputation");
        }
        continue;
      }
      for (mlir::Value result : operation.getResults()) {
        for (mlir::Value operand : operation.getOperands()) {
          if (unsafe.contains(operand)) {
            unsafe.insert(result);
            break;
          }
        }
      }
    }
    return mlir::success();
  }

  mlir::LogicalResult allocateSharedGlobals() {
    auto module = function->getParentOfType<mlir::ModuleOp>();
    for (mlir::Operation &operation : originalEntry->getOperations()) {
      auto address = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(&operation);
      if (!address)
        continue;
      llvm::StringRef name = address.getGlobalName();
      if (name == "blockIdx" || name == "blockDim" || name == "threadIdx" ||
          name == "gridDim" || sharedGlobals.count(name))
        continue;
      auto global = module.lookupSymbol<mlir::LLVM::GlobalOp>(name);
      if (!global)
        return address.emitError("shared global has no definition");
      auto array = mlir::dyn_cast<mlir::LLVM::LLVMArrayType>(global.getType());
      if (!array || !isScalar(array.getElementType()))
        return address.emitError("only fixed scalar shared arrays are supported");
      auto type = mlir::MemRefType::get(
          static_cast<int64_t>(array.getNumElements()), array.getElementType(),
          nullptr, ub());
      auto allocation = builder.create<mlir::memref::AllocOp>(location, type);
      sharedGlobals[name] = allocation.getResult();
    }
    return mlir::success();
  }

  mlir::LogicalResult lowerCooperativeBody() {
    auto baseScalars = scalars;
    auto basePointers = pointers;
    for (unsigned phase = 0; phase < 2; ++phase) {
      if (phase != 0)
        builder.setInsertionPointAfter(threadLoop);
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
      mlir::Block *bodyEntry = builder.createBlock(bodyRegion);
      blocks.clear();
      blocks[originalEntry] = bodyEntry;
      scalars = baseScalars;
      pointers = basePointers;
      builtinAddresses.clear();
      builtinComponents.clear();
      returnBlock = nullptr;
      if (mlir::failed(createMappedBlocks())) {
        lowered.erase();
        return mlir::failure();
      }
      builder.setInsertionPointToEnd(bodyEntry);
      bool afterBarrier = false;
      for (mlir::Operation &operation : originalEntry->getOperations()) {
        if (&operation == barrierOperation) {
          afterBarrier = true;
          continue;
        }
        if (mlir::isa<mlir::LLVM::ReturnOp>(&operation))
          continue;
        if (mlir::isa<mlir::LLVM::StoreOp>(&operation) &&
            ((phase == 0 && afterBarrier) || (phase == 1 && !afterBarrier)))
          continue;
        if (mlir::failed(lowerOperation(operation))) {
          lowered.erase();
          return mlir::failure();
        }
      }
      builder.create<mlir::cf::BranchOp>(location, returnBlock);
      builder.setInsertionPointToStart(returnBlock);
      builder.create<mlir::scf::YieldOp>(location);
      builder.setInsertionPointToEnd(threadLoop.getBody());
      builder.create<mlir::scf::YieldOp>(location);
    }
    builder.setInsertionPointAfter(nativeGrid ? blockLoop : threadLoop);
    builder.create<mlir::func::ReturnOp>(location);
    function.erase();
    return mlir::success();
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
    else if (floating && mlir::isa<mlir::LLVM::FDivOp>(&operation))
      result = builder.create<mlir::arith::DivFOp>(location, left, right);
    else if (integer && mlir::isa<mlir::LLVM::SDivOp>(&operation))
      result = builder.create<mlir::arith::DivSIOp>(location, left, right);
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
    if (mlir::isa<mlir::LLVM::UIToFPOp, mlir::LLVM::SIToFPOp>(&operation)) {
      if (!input.getType().isSignlessInteger() ||
          !(resultType.isF32() || resultType.isF64()))
        return fail(operation, "integer-to-floating-point cast has invalid types");
      mlir::Value result;
      if (mlir::isa<mlir::LLVM::UIToFPOp>(&operation))
        result = builder.create<mlir::arith::UIToFPOp>(location, resultType, input);
      else
        result = builder.create<mlir::arith::SIToFPOp>(location, resultType, input);
      scalars[operation.getResult(0)] = result;
      return mlir::success();
    }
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

  mlir::Value builtinValue(llvm::StringRef name, unsigned component) {
    if (!threeD) {
      if (name == "blockIdx") return blockId;
      if (name == "blockDim") return blockSize;
      if (name == "threadIdx") return threadId;
      return gridSize;
    }
    if (name == "blockDim") {
      if (component == 0) return blockSizeX;
      if (component == 1) return blockSizeY;
      return blockSizeZ;
    }
    if (name == "gridDim") {
      if (component == 0) return gridSize;
      if (component == 1) return gridSizeY;
      return gridSizeZ;
    }
    mlir::Value linear = name == "blockIdx" ? blockId : threadId;
    mlir::Value x = name == "blockIdx" ? gridSize : blockSizeX;
    mlir::Value y = name == "blockIdx" ? gridSizeY : blockSizeY;
    if (component == 0)
      return builder.create<mlir::arith::RemUIOp>(location, linear, x);
    mlir::Value quotient = builder.create<mlir::arith::DivUIOp>(location, linear, x);
    if (component == 1)
      return builder.create<mlir::arith::RemUIOp>(location, quotient, y);
    mlir::Value plane = builder.create<mlir::arith::MulIOp>(location, x, y);
    return builder.create<mlir::arith::DivUIOp>(location, linear, plane);
  }

  mlir::LogicalResult lowerOperation(mlir::Operation &operation) {
    if (auto constant = mlir::dyn_cast<mlir::LLVM::ConstantOp>(&operation)) {
      if (!isScalar(constant.getType())) {
        if (constant.getResult().use_empty())
          return mlir::success();
        return fail(operation, "only integer and floating-point constants are supported");
      }
      auto value = mlir::dyn_cast<mlir::TypedAttr>(constant.getValue());
      if (!value)
        return fail(operation, "constant has no typed value");
      scalars[constant.getResult()] =
          builder.create<mlir::arith::ConstantOp>(location, value);
      return mlir::success();
    }
    if (auto address = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(&operation)) {
      llvm::StringRef name = address.getGlobalName();
      auto shared = sharedGlobals.find(name);
      if (shared != sharedGlobals.end()) {
        pointers[address.getResult()] = LoweredPointer{shared->second, zero};
        return mlir::success();
      }
      if (name != "blockIdx" && name != "blockDim" && name != "threadIdx" &&
          name != "gridDim")
        return fail(operation, "unsupported placeholder global");
      builtinAddresses[address.getResult()] = name;
      return mlir::success();
    }
    if (auto cast = mlir::dyn_cast<mlir::LLVM::AddrSpaceCastOp>(&operation)) {
      auto shared = pointers.find(cast.getOperand());
      if (shared != pointers.end()) {
        pointers[cast.getResult()] = shared->second;
        return mlir::success();
      }
      auto found = builtinAddresses.find(cast.getOperand());
      if (found == builtinAddresses.end())
        return fail(operation, "unsupported device pointer address-space cast");
      builtinAddresses[cast.getResult()] = found->second;
      return mlir::success();
    }
    if (auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(&operation)) {
      auto builtin = builtinAddresses.find(load.getOperand());
      auto component = builtinComponents.find(load.getOperand());
      if (builtin != builtinAddresses.end() || component != builtinComponents.end()) {
        llvm::StringRef name;
        unsigned dimension = 0;
        if (builtin != builtinAddresses.end()) {
          name = builtin->second;
        } else {
          name = component->second.first;
          dimension = component->second.second;
        }
        if (!load.getType().isSignlessInteger(32))
          return fail(operation, "CUDA builtin components must be i32");
        mlir::Value source = builtinValue(name, dimension);
        if (!source)
          return fail(operation, "CUDA builtin requires the thread-block execution mode");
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
      auto builtin = builtinAddresses.find(gep.getOperand(0));
      if (builtin != builtinAddresses.end()) {
        auto indices = gep.getRawConstantIndices();
        if (indices.size() != 2 || indices[1] < 0 || indices[1] > 2)
          return fail(operation, "unsupported CUDA builtin component GEP");
        unsigned component = static_cast<unsigned>(indices[1]);
        if (component != 0 && !threeD)
          return fail(operation, "CUDA builtin y/z components require three-dimensional mode");
        builtinComponents[gep.getResult()] = {builtin->second, component};
        return mlir::success();
      }
      LoweredPointer base;
      if (mlir::failed(pointer(gep.getOperand(0), base, operation)))
        return fail(operation, "unsupported GEP base or missing operand");
      unsigned indexOperand = 1;
      if (gep.getNumOperands() == 3) {
        auto first = gep.getOperand(1).getDefiningOp<mlir::LLVM::ConstantOp>();
        auto value = first ? mlir::dyn_cast<mlir::IntegerAttr>(first.getValue())
                           : mlir::IntegerAttr();
        if (!value || !value.getValue().isZero())
          return fail(operation, "shared array GEP must start with a zero index");
        indexOperand = 2;
      } else if (gep.getNumOperands() != 2) {
        return fail(operation, "only one-dimensional dynamic GEPs are supported");
      }
      mlir::Value offset;
      if (mlir::failed(index(gep.getOperand(indexOperand), offset, operation)))
        return fail(operation, "unsupported GEP index");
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
                  mlir::LLVM::FDivOp, mlir::LLVM::SDivOp, mlir::LLVM::AndOp,
                  mlir::LLVM::OrOp, mlir::LLVM::XOrOp, mlir::LLVM::ShlOp>(&operation))
      return binary(operation);
    if (mlir::isa<mlir::LLVM::ZExtOp, mlir::LLVM::SExtOp,
                  mlir::LLVM::TruncOp, mlir::LLVM::UIToFPOp,
                  mlir::LLVM::SIToFPOp>(&operation))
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
    if (auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(&operation)) {
      if (!nativeDeviceCalls)
        return fail(operation, "device call was not inlined; indirect, recursive, and noinline calls are unsupported");
      auto callee = call.getCallee();
      if (!callee)
        return fail(operation, "indirect native device calls are unsupported");
      llvm::SmallVector<mlir::Value> operands;
      for (mlir::Value operand : call.getOperands()) {
        mlir::Value mapped;
        if (mlir::failed(scalar(operand, mapped, operation)))
          return mlir::failure();
        operands.push_back(mapped);
      }
      auto loweredCall = builder.create<mlir::func::CallOp>(
          location, *callee, call->getResultTypes(), operands);
      for (unsigned index = 0; index < call->getNumResults(); ++index)
        scalars[call->getResult(index)] = loweredCall->getResult(index);
      return mlir::success();
    }
    return fail(operation, "unsupported LLVM kernel instruction");
  }

  mlir::LLVM::LLVMFuncOp function;
  mlir::OpBuilder builder;
  mlir::Location location;
  mlir::Block *originalEntry;
  bool threadBlock;
  bool nativeDeviceCalls;
  bool threeD;
  bool nativeGrid;
  bool usesGridDim = false;
  bool cooperative = false;
  mlir::Operation *barrierOperation = nullptr;
  mlir::func::FuncOp lowered;
  mlir::scf::ForOp blockLoop;
  mlir::scf::ForOp threadLoop;
  mlir::Block *returnBlock = nullptr;
  mlir::Region *bodyRegion = nullptr;
  mlir::Value zero;
  mlir::Value blockId;
  mlir::Value blockSize;
  mlir::Value gridSize;
  mlir::Value gridSizeY;
  mlir::Value gridSizeZ;
  mlir::Value blockSizeX;
  mlir::Value blockSizeY;
  mlir::Value blockSizeZ;
  mlir::Value threadId;
  llvm::DenseMap<mlir::Value, mlir::Value> scalars;
  llvm::DenseMap<mlir::Value, LoweredPointer> pointers;
  llvm::DenseMap<llvm::StringRef, mlir::Value> sharedGlobals;
  llvm::DenseMap<mlir::Value, llvm::StringRef> builtinAddresses;
  llvm::DenseMap<mlir::Value, std::pair<llvm::StringRef, unsigned>> builtinComponents;
  llvm::DenseMap<mlir::Block *, mlir::Block *> blocks;
};
} // namespace

mlir::LogicalResult lowerStraightLineKernel(mlir::LLVM::LLVMFuncOp function,
                                             bool nativeDeviceCalls) {
  return KernelLowering(function, false, nativeDeviceCalls).run();
}

mlir::LogicalResult lowerThreadBlockKernel(mlir::LLVM::LLVMFuncOp function,
                                            bool nativeDeviceCalls, bool threeD,
                                            bool nativeGrid) {
  return KernelLowering(function, true, nativeDeviceCalls, threeD, nativeGrid).run();
}
