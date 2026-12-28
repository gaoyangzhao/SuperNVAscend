#include "ExplicitBlock.h"
#include "DeviceFunction.h"
#include "KernelABI.h"
#include "StraightLine.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <functional>

namespace {
using mlir::Block;
using mlir::Operation;
using mlir::Value;

llvm::SmallVector<Operation *> meaningfulOps(Block &block) {
  llvm::SmallVector<Operation *> result;
  for (Operation &op : block) {
    if (!mlir::isa<mlir::LLVM::ConstantOp>(&op))
      result.push_back(&op);
  }
  return result;
}

bool matchDirectReduction(mlir::LLVM::LLVMFuncOp function) {
  auto &blocks = function.getBody().getBlocks();
  if (blocks.size() != 3 && blocks.size() != 4)
    return false;
  auto it = blocks.begin();
  Block &entry = *it++;
  Block *preheader = nullptr;
  if (blocks.size() == 4)
    preheader = &*it++;
  Block &exit = *it++;
  Block &loop = *it;
  auto entryOps = meaningfulOps(entry);
  auto exitOps = meaningfulOps(exit);
  auto loopOps = meaningfulOps(loop);
  if (entryOps.size() != 2 || exitOps.size() != 4 || loopOps.size() != 11)
    return false;

  auto input = entry.getArgument(0);
  auto output = entry.getArgument(1);
  auto nPacks = entry.getArgument(2);
  auto zeroCompare = mlir::dyn_cast<mlir::LLVM::ICmpOp>(entryOps[0]);
  auto entryBranch = mlir::dyn_cast<mlir::LLVM::CondBrOp>(entryOps[1]);
  if (!zeroCompare || !entryBranch || zeroCompare.getOperand(0) != nPacks)
    return false;
  if (preheader) {
    auto preheaderOps = meaningfulOps(*preheader);
    auto preheaderBranch = preheaderOps.empty()
                               ? mlir::LLVM::BrOp()
                               : mlir::dyn_cast<mlir::LLVM::BrOp>(preheaderOps[0]);
    if (preheaderOps.size() != 1 || !preheaderBranch ||
        preheaderBranch.getDest() != &loop ||
        preheaderBranch.getDestOperands().size() != 3)
      return false;
  }

  auto shift = mlir::dyn_cast<mlir::LLVM::ShlOp>(loopOps[0]);
  auto address0 = mlir::dyn_cast<mlir::LLVM::GEPOp>(loopOps[1]);
  auto load0 = mlir::dyn_cast<mlir::LLVM::LoadOp>(loopOps[2]);
  auto offset1 = mlir::dyn_cast<mlir::LLVM::OrOp>(loopOps[3]);
  auto address1 = mlir::dyn_cast<mlir::LLVM::GEPOp>(loopOps[4]);
  auto load1 = mlir::dyn_cast<mlir::LLVM::LoadOp>(loopOps[5]);
  auto add0 = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[6]);
  auto add1 = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[7]);
  auto increment = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[8]);
  auto bound = mlir::dyn_cast<mlir::LLVM::ICmpOp>(loopOps[9]);
  auto loopBranch = mlir::dyn_cast<mlir::LLVM::CondBrOp>(loopOps[10]);
  if (!shift || !address0 || !load0 || !offset1 || !address1 || !load1 ||
      !add0 || !add1 || !increment || !bound || !loopBranch)
    return false;
  if (shift.getOperand(0) != loop.getArgument(2) ||
      address0.getOperand(0) != input ||
      address0.getOperand(1) != shift.getResult() ||
      offset1.getOperand(0) != shift.getResult() ||
      address1.getOperand(0) != input ||
      address1.getOperand(1) != offset1.getResult() ||
      add0.getOperand(0) != load0.getResult() ||
      add0.getOperand(1) != loop.getArgument(0) ||
      add1.getOperand(0) != load1.getResult() ||
      add1.getOperand(1) != loop.getArgument(1) ||
      increment.getOperand(0) != loop.getArgument(2) ||
      bound.getOperand(0) != increment.getResult() ||
      bound.getOperand(1) != nPacks ||
      loopBranch.getTrueDest() != &exit ||
      loopBranch.getFalseDest() != &loop)
    return false;

  auto store0 = mlir::dyn_cast<mlir::LLVM::StoreOp>(exitOps[0]);
  auto outputNext = mlir::dyn_cast<mlir::LLVM::GEPOp>(exitOps[1]);
  auto store1 = mlir::dyn_cast<mlir::LLVM::StoreOp>(exitOps[2]);
  if (!store0 || !outputNext || !store1 ||
      !mlir::isa<mlir::LLVM::ReturnOp>(exitOps[3]))
    return false;
  if (store0.getOperand(0) != exit.getArgument(1) ||
      store0.getOperand(1) != output || outputNext.getOperand(0) != output ||
      store1.getOperand(0) != exit.getArgument(0) ||
      store1.getOperand(1) != outputNext.getResult())
    return false;
  auto exitValues = loopBranch.getTrueDestOperands();
  return exitValues.size() == 2 && exitValues[0] == add1.getResult() &&
         exitValues[1] == add0.getResult();
}

bool matchReduction(mlir::LLVM::LLVMFuncOp function) {
  if (function.getBody().front().getNumArguments() == 3)
    return matchDirectReduction(function);
  auto &blocks = function.getBody().getBlocks();
  if (blocks.size() != 4)
    return false;
  auto it = blocks.begin();
  Block &entry = *it++;
  Block &preheader = *it++;
  Block &exit = *it++;
  Block &loop = *it;

  auto entryOps = meaningfulOps(entry);
  auto preheaderOps = meaningfulOps(preheader);
  auto exitOps = meaningfulOps(exit);
  auto loopOps = meaningfulOps(loop);
  if (entryOps.size() != 4 || preheaderOps.size() != 3 ||
      exitOps.size() != 6 || loopOps.size() != 11) {
    function.emitError("unsupported reduction block or operation counts");
    return false;
  }

  auto nPacksGEP = mlir::dyn_cast<mlir::LLVM::GEPOp>(entryOps[0]);
  auto nPacksLoad = mlir::dyn_cast<mlir::LLVM::LoadOp>(entryOps[1]);
  auto zeroCompare = mlir::dyn_cast<mlir::LLVM::ICmpOp>(entryOps[2]);
  auto entryBranch = mlir::dyn_cast<mlir::LLVM::CondBrOp>(entryOps[3]);
  if (!nPacksGEP || !nPacksLoad || !zeroCompare || !entryBranch ||
      zeroCompare.getOperand(0) != nPacksLoad.getResult()) {
    function.emitError("unsupported reduction entry");
    return false;
  }

  auto inputGEP = mlir::dyn_cast<mlir::LLVM::GEPOp>(preheaderOps[0]);
  auto inputLoad = mlir::dyn_cast<mlir::LLVM::LoadOp>(preheaderOps[1]);
  auto preheaderBranch = mlir::dyn_cast<mlir::LLVM::BrOp>(preheaderOps[2]);
  if (!inputGEP || !inputLoad || !preheaderBranch ||
      preheaderBranch.getDest() != &loop ||
      preheaderBranch.getDestOperands().size() != 3) {
    function.emitError("unsupported reduction preheader");
    return false;
  }

  auto shift = mlir::dyn_cast<mlir::LLVM::ShlOp>(loopOps[0]);
  auto address0 = mlir::dyn_cast<mlir::LLVM::GEPOp>(loopOps[1]);
  auto load0 = mlir::dyn_cast<mlir::LLVM::LoadOp>(loopOps[2]);
  auto offset1 = mlir::dyn_cast<mlir::LLVM::OrOp>(loopOps[3]);
  auto address1 = mlir::dyn_cast<mlir::LLVM::GEPOp>(loopOps[4]);
  auto load1 = mlir::dyn_cast<mlir::LLVM::LoadOp>(loopOps[5]);
  auto add0 = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[6]);
  auto add1 = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[7]);
  auto increment = mlir::dyn_cast<mlir::LLVM::AddOp>(loopOps[8]);
  auto bound = mlir::dyn_cast<mlir::LLVM::ICmpOp>(loopOps[9]);
  auto loopBranch = mlir::dyn_cast<mlir::LLVM::CondBrOp>(loopOps[10]);
  if (!shift || !address0 || !load0 || !offset1 || !address1 || !load1 ||
      !add0 || !add1 || !increment || !bound || !loopBranch) {
    function.emitError("unsupported reduction loop operations");
    return false;
  }
  if (shift.getOperand(0) != loop.getArgument(2) ||
      address0.getOperand(0) != inputLoad.getResult() ||
      address0.getOperand(1) != shift.getResult() ||
      offset1.getOperand(0) != shift.getResult() ||
      address1.getOperand(0) != inputLoad.getResult() ||
      address1.getOperand(1) != offset1.getResult() ||
      add0.getOperand(0) != load0.getResult() ||
      add0.getOperand(1) != loop.getArgument(0) ||
      add1.getOperand(0) != load1.getResult() ||
      add1.getOperand(1) != loop.getArgument(1) ||
      increment.getOperand(0) != loop.getArgument(2) ||
      bound.getOperand(0) != increment.getResult() ||
      bound.getOperand(1) != nPacksLoad.getResult() ||
      loopBranch.getTrueDest() != &exit ||
      loopBranch.getFalseDest() != &loop) {
    function.emitError("unsupported reduction loop dependencies");
    return false;
  }

  auto outputGEP = mlir::dyn_cast<mlir::LLVM::GEPOp>(exitOps[0]);
  auto outputLoad = mlir::dyn_cast<mlir::LLVM::LoadOp>(exitOps[1]);
  auto store0 = mlir::dyn_cast<mlir::LLVM::StoreOp>(exitOps[2]);
  auto outputNext = mlir::dyn_cast<mlir::LLVM::GEPOp>(exitOps[3]);
  auto store1 = mlir::dyn_cast<mlir::LLVM::StoreOp>(exitOps[4]);
  if (!outputGEP || !outputLoad || !store0 || !outputNext || !store1 ||
      !mlir::isa<mlir::LLVM::ReturnOp>(exitOps[5])) {
    function.emitError("unsupported reduction exit operations");
    return false;
  }
  if (store0.getOperand(0) != exit.getArgument(1) ||
      store0.getOperand(1) != outputLoad.getResult() ||
      outputNext.getOperand(0) != outputLoad.getResult() ||
      store1.getOperand(0) != exit.getArgument(0) ||
      store1.getOperand(1) != outputNext.getResult()) {
    function.emitError("unsupported reduction exit operands");
    return false;
  }
  auto exitValues = loopBranch.getTrueDestOperands();
  if (exitValues.size() != 2 || exitValues[0] != add1.getResult() ||
      exitValues[1] != add0.getResult()) {
    function.emitError("unsupported reduction exit block arguments");
    return false;
  }

  return true;
}

void emitReduction(mlir::LLVM::LLVMFuncOp function) {
  mlir::OpBuilder builder(function);
  auto location = function.getLoc();
  auto *context = function.getContext();
  auto gm = mlir::parseAttribute("#hivm.address_space<gm>", context);
  auto inputType = mlir::MemRefType::get(mlir::ShapedType::kDynamic,
                                         builder.getI64Type(), nullptr, gm);
  auto outputType = mlir::MemRefType::get(mlir::ShapedType::kDynamic,
                                          builder.getI64Type(), nullptr, gm);
  llvm::SmallVector<mlir::Type> functionInputs{inputType, outputType,
                                                builder.getI64Type()};
  auto functionType = builder.getFunctionType(functionInputs, mlir::TypeRange{});
  auto lowered = builder.create<mlir::func::FuncOp>(
      location, function.getName(), functionType);
  lowered->setAttr("hacc.entry", builder.getUnitAttr());
  lowered->setAttr("hacc.function_kind",
                   mlir::parseAttribute("#hacc.function_kind<DEVICE>", context));

  mlir::Block *entry = lowered.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  auto c0 = builder.create<mlir::arith::ConstantIndexOp>(location, 0);
  auto c1 = builder.create<mlir::arith::ConstantIndexOp>(location, 1);
  auto c2 = builder.create<mlir::arith::ConstantIndexOp>(location, 2);
  auto init = builder.create<mlir::arith::ConstantIntOp>(location, 0, 64);
  auto nPacks = entry->getArgument(2);
  auto n = builder.create<mlir::arith::IndexCastOp>(
      location, builder.getIndexType(), nPacks);
  llvm::SmallVector<mlir::Value> initialValues{init, init};
  auto loop = builder.create<mlir::scf::ForOp>(
      location, c0, n, c1, initialValues);

  builder.setInsertionPointToStart(loop.getBody());
  auto iv = loop.getBody()->getArgument(0);
  auto sum0 = loop.getBody()->getArgument(1);
  auto sum1 = loop.getBody()->getArgument(2);
  auto offset0 = builder.create<mlir::arith::MulIOp>(location, iv, c2);
  auto offset1 = builder.create<mlir::arith::AddIOp>(location, offset0, c1);
  auto first = builder.create<mlir::memref::LoadOp>(
      location, lowered.getArgument(0), mlir::ValueRange{offset0});
  first->setAttr("disableDCache", builder.getI32IntegerAttr(0));
  auto second = builder.create<mlir::memref::LoadOp>(
      location, lowered.getArgument(0), mlir::ValueRange{offset1});
  second->setAttr("disableDCache", builder.getI32IntegerAttr(0));
  auto next0 = builder.create<mlir::arith::AddIOp>(location, sum0, first);
  auto next1 = builder.create<mlir::arith::AddIOp>(location, sum1, second);
  llvm::SmallVector<mlir::Value> yieldedValues{next0, next1};
  builder.create<mlir::scf::YieldOp>(location, yieldedValues);

  builder.setInsertionPointAfter(loop);
  auto store0 = builder.create<mlir::memref::StoreOp>(
      location, loop.getResult(0), lowered.getArgument(1),
      mlir::ValueRange{c0});
  store0->setAttr("disableDCache", builder.getI32IntegerAttr(0));
  auto store1 = builder.create<mlir::memref::StoreOp>(
      location, loop.getResult(1), lowered.getArgument(1),
      mlir::ValueRange{c1});
  store1->setAttr("disableDCache", builder.getI32IntegerAttr(0));
  builder.create<mlir::func::ReturnOp>(location);
  function.erase();
}

class NVVMToHIVMPass final
    : public mlir::PassWrapper<NVVMToHIVMPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  NVVMToHIVMPass() = default;
  NVVMToHIVMPass(const NVVMToHIVMPass &other) : PassWrapper(other) {}

  mlir::StringRef getArgument() const final {
    return "super-nvvm-to-hivm";
  }

  mlir::StringRef getDescription() const final {
    return "Lower supported NVVM/LLVM kernels to AscendNPU IR";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const final {
    registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                    mlir::cf::ControlFlowDialect, mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect>();
  }

  Pass::Option<std::string> straightLineKernels{
      *this, "straight-line-kernels",
      llvm::cl::desc("Comma-separated kernels for direct straight-line lowering"),
      llvm::cl::init("CopyKernel,VolatileCopyKernel,ScaleKernel,AffineKernel,AxpyKernel")};

  Pass::Option<std::string> threadBlockKernels{
      *this, "thread-block-kernels",
      llvm::cl::desc("Comma-separated kernels using logical thread-block lowering"),
      llvm::cl::init("")};

  Pass::Option<bool> nativeDeviceCalls{
      *this, "native-device-calls",
      llvm::cl::desc("Lower direct scalar device functions to native func.call"),
      llvm::cl::init(false)};

  Pass::Option<bool> nativeGrid{
      *this, "native-grid",
      llvm::cl::desc("Schedule logical blocks on persistent native workers"),
      llvm::cl::init(false)};

  Pass::Option<std::string> threeDKernels{
      *this, "three-d-kernels",
      llvm::cl::desc("Comma-separated thread-block kernels with 3D grid/block ABI"),
      llvm::cl::init("")};

  Pass::Option<std::string> abiOutput{
      *this, "abi-output",
      llvm::cl::desc("Write JSON ABI metadata for selected generic kernels"),
      llvm::cl::init("")};

  void runOnOperation() final {
    llvm::SmallVector<llvm::StringRef> straightLineNames;
    llvm::SmallVector<llvm::StringRef> threadBlockNames;
    llvm::StringRef(straightLineKernels.getValue())
        .split(straightLineNames, ',', -1, false);
    llvm::StringRef(threadBlockKernels.getValue())
        .split(threadBlockNames, ',', -1, false);
    llvm::SmallVector<llvm::StringRef> threeDNames;
    llvm::StringRef(threeDKernels.getValue()).split(threeDNames, ',', -1, false);
    if (nativeGrid && threadBlockNames.empty()) {
      getOperation().emitError("native-grid requires at least one thread-block kernel");
      signalPassFailure();
      return;
    }
    if (nativeGrid && !threeDNames.empty()) {
      getOperation().emitError("native-grid currently supports only one-dimensional grids");
      signalPassFailure();
      return;
    }
    for (llvm::StringRef name : threeDNames) {
      if (!llvm::is_contained(threadBlockNames, name)) {
        getOperation().emitError("3D kernel must also use thread-block mode: " + name);
        signalPassFailure();
        return;
      }
    }
    for (llvm::StringRef name : threadBlockNames) {
      if (llvm::is_contained(straightLineNames, name)) {
        getOperation().emitError("kernel selected for two execution modes: " + name);
        signalPassFailure();
        return;
      }
    }
    bool loweredBuiltins = false;
    bool succeeded = true;
    llvm::SmallVector<KernelABI> kernelABIs;
    if (nativeDeviceCalls) {
      llvm::DenseMap<llvm::StringRef, mlir::LLVM::LLVMFuncOp> definitions;
      getOperation().walk([&](mlir::LLVM::LLVMFuncOp function) {
        definitions[function.getName()] = function;
      });
      llvm::DenseSet<llvm::StringRef> visited;
      llvm::DenseSet<llvm::StringRef> active;
      llvm::SmallVector<mlir::LLVM::LLVMFuncOp> helpers;
      std::function<bool(mlir::LLVM::LLVMFuncOp)> collect =
          [&](mlir::LLVM::LLVMFuncOp function) -> bool {
        for (Block &block : function.getBody()) {
          for (Operation &operation : block) {
            auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(&operation);
            if (!call)
              continue;
            auto callee = call.getCallee();
            if (!callee) {
              call.emitError("kernel ") << function.getName()
                                        << ": indirect native device calls are unsupported";
              return false;
            }
            if (*callee == "SuperCudaSyncThreads")
              continue;
            auto target = definitions.find(*callee);
            if (target == definitions.end()) {
              call.emitError("kernel ") << function.getName()
                                        << ": native device callee has no definition: " << *callee;
              return false;
            }
            if (llvm::is_contained(threadBlockNames, *callee) ||
                llvm::is_contained(straightLineNames, *callee)) {
              call.emitError("kernel ") << function.getName()
                                        << ": calls between selected kernels are unsupported";
              return false;
            }
            if (active.contains(*callee)) {
              call.emitError("kernel ") << function.getName()
                                        << ": recursive native device call graph is unsupported: " << *callee;
              return false;
            }
            if (visited.contains(*callee))
              continue;
            active.insert(*callee);
            if (!collect(target->second))
              return false;
            active.erase(*callee);
            visited.insert(*callee);
            helpers.push_back(target->second);
          }
        }
        return true;
      };
      for (llvm::StringRef name : straightLineNames) {
        auto function = definitions.find(name);
        if (function != definitions.end() && !collect(function->second)) {
          signalPassFailure();
          return;
        }
      }
      for (llvm::StringRef name : threadBlockNames) {
        auto function = definitions.find(name);
        if (function != definitions.end() && !collect(function->second)) {
          signalPassFailure();
          return;
        }
      }
      for (mlir::LLVM::LLVMFuncOp helper : helpers) {
        if (mlir::failed(lowerScalarDeviceFunction(helper))) {
          signalPassFailure();
          return;
        }
      }
    }
    getOperation().walk([&](mlir::LLVM::LLVMFuncOp function) {
      if (function.getName() == "BlockAdd") {
        if (!matchExplicitBlockAdd(function)) {
          function.emitError("unsupported explicit block-indexed kernel structure");
          signalPassFailure();
          succeeded = false;
          return;
        }
        std::string name = function.getName().str();
        auto accesses = captureKernelAccesses(function);
        getOperation()->setAttr("memref.memref_as_ptr",
                                mlir::UnitAttr::get(&getContext()));
        emitExplicitBlockAdd(function);
        if (mlir::failed(appendKernelABI(getOperation(), name, false, accesses,
                                         false, kernelABIs))) {
          signalPassFailure();
          succeeded = false;
        }
        loweredBuiltins = true;
        return;
      }
      if (llvm::is_contained(threadBlockNames, function.getName())) {
        std::string name = function.getName().str();
        auto accesses = captureKernelAccesses(function);
        getOperation()->setAttr("memref.memref_as_ptr",
                                mlir::UnitAttr::get(&getContext()));
        bool threeD = llvm::is_contained(threeDNames, function.getName());
        if (mlir::failed(lowerThreadBlockKernel(function, nativeDeviceCalls, threeD,
                                                nativeGrid)) ||
            mlir::failed(appendKernelABI(getOperation(), name, true, accesses,
                                         nativeGrid, kernelABIs))) {
          signalPassFailure();
          succeeded = false;
          return;
        }
        loweredBuiltins = true;
        return;
      }
      if (llvm::is_contained(straightLineNames, function.getName())) {
        std::string name = function.getName().str();
        auto accesses = captureKernelAccesses(function);
        getOperation()->setAttr("memref.memref_as_ptr",
                                mlir::UnitAttr::get(&getContext()));
        if (mlir::failed(lowerStraightLineKernel(function, nativeDeviceCalls)) ||
            mlir::failed(appendKernelABI(getOperation(), name, false, accesses,
                                         false, kernelABIs))) {
          signalPassFailure();
          succeeded = false;
          return;
        }
        loweredBuiltins = true;
        return;
      }
      if (function.getName() != "PackedReductionKernel")
        return;
      if (!matchReduction(function)) {
        function.emitError("unsupported NVVM reduction structure");
        signalPassFailure();
        succeeded = false;
        return;
      }
      getOperation()->setAttr("memref.memref_as_ptr",
                              mlir::UnitAttr::get(&getContext()));
      emitReduction(function);
    });
    if (!succeeded)
      return;
    if (loweredBuiltins &&
        mlir::failed(removeBuiltinGlobals(getOperation()))) {
      signalPassFailure();
      return;
    }
    if (!abiOutput.getValue().empty() &&
        mlir::failed(writeKernelABIs(getOperation(), abiOutput.getValue(), kernelABIs)))
      signalPassFailure();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK mlir::PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "SuperNVAscend", "0.1.0", []() {
            mlir::PassRegistration<NVVMToHIVMPass>();
          }};
}
