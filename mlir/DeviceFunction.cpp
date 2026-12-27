#include "DeviceFunction.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/AsmParser/AsmParser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace {
class ScalarDeviceFunction {
public:
    ScalarDeviceFunction(mlir::LLVM::LLVMFuncOp function)
        : function(function), builder(function), location(function.getLoc()) {}

    mlir::LogicalResult run() {
        if (function.getBody().empty())
            return function.emitError("native device function requires a body");
        mlir::LLVM::ReturnOp signatureReturn;
        for (mlir::Block &block : function.getBody()) {
            for (mlir::Operation &operation : block) {
                auto result = mlir::dyn_cast<mlir::LLVM::ReturnOp>(&operation);
                if (result && !signatureReturn)
                    signatureReturn = result;
            }
        }
        if (!signatureReturn)
            return function.emitError("native device function requires a return");
        llvm::SmallVector<mlir::Type> inputs;
        for (mlir::BlockArgument argument : function.getBody().front().getArguments()) {
            if (!scalar(argument.getType()))
                return function.emitError("native device functions require scalar parameters");
            inputs.push_back(argument.getType());
        }
        llvm::SmallVector<mlir::Type> results;
        for (mlir::Value value : signatureReturn.getOperands()) {
            if (!scalar(value.getType()))
                return function.emitError("native device functions require scalar results");
            results.push_back(value.getType());
        }
        lowered = builder.create<mlir::func::FuncOp>(
            location, function.getName(), builder.getFunctionType(inputs, results));
        lowered->setAttr("hacc.function_kind",
                         mlir::parseAttribute("#hacc.function_kind<DEVICE>",
                                              function.getContext()));
        mlir::Block *entry = lowered.addEntryBlock();
        builder.setInsertionPointToStart(entry);
        blocks[&function.getBody().front()] = entry;
        for (mlir::BlockArgument argument : function.getBody().front().getArguments())
            scalars[argument] = entry->getArgument(argument.getArgNumber());
        for (mlir::Block &block : function.getBody()) {
            if (&block == &function.getBody().front())
                continue;
            llvm::SmallVector<mlir::Type> types;
            llvm::SmallVector<mlir::Location> locations;
            for (mlir::BlockArgument argument : block.getArguments()) {
                if (!scalar(argument.getType()))
                    return function.emitError("native device CFG arguments must be scalar");
                types.push_back(argument.getType());
                locations.push_back(argument.getLoc());
            }
            mlir::Block *mapped = builder.createBlock(&lowered.getBody(), lowered.getBody().end(),
                                                      types, locations);
            blocks[&block] = mapped;
            for (mlir::BlockArgument argument : block.getArguments())
                scalars[argument] = mapped->getArgument(argument.getArgNumber());
        }
        for (mlir::Block &block : function.getBody()) {
            builder.setInsertionPointToEnd(blocks[&block]);
            for (mlir::Operation &operation : block) {
                if (mlir::failed(lower(operation))) {
                    lowered.erase();
                    return mlir::failure();
                }
            }
        }
        function.erase();
        return mlir::success();
    }

private:
    static bool scalar(mlir::Type type) {
        return type.isSignlessInteger() || type.isF32() || type.isF64();
    }

    mlir::LogicalResult fail(mlir::Operation &operation, const llvm::Twine &message) {
        return operation.emitError("kernel ") << function.getName() << ": " << message;
    }

    mlir::LogicalResult value(mlir::Value original, mlir::Value &mapped,
                              mlir::Operation &operation) {
        auto found = scalars.find(original);
        if (found == scalars.end())
            return fail(operation, "unavailable native device-function operand");
        mapped = found->second;
        return mlir::success();
    }

    mlir::LogicalResult binary(mlir::Operation &operation) {
        mlir::Value left, right;
        if (mlir::failed(value(operation.getOperand(0), left, operation)) ||
            mlir::failed(value(operation.getOperand(1), right, operation)))
            return mlir::failure();
        mlir::Type type = operation.getResult(0).getType();
        if (left.getType() != right.getType() || type != left.getType())
            return fail(operation, "native call binary operand types differ");
        bool integer = type.isSignlessInteger();
        bool floating = type.isF32() || type.isF64();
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
        else if (integer && mlir::isa<mlir::LLVM::ShlOp>(&operation))
            result = builder.create<mlir::arith::ShLIOp>(location, left, right);
        else if (integer && mlir::isa<mlir::LLVM::AndOp>(&operation))
            result = builder.create<mlir::arith::AndIOp>(location, left, right);
        else if (integer && mlir::isa<mlir::LLVM::OrOp>(&operation))
            result = builder.create<mlir::arith::OrIOp>(location, left, right);
        else if (integer && mlir::isa<mlir::LLVM::XOrOp>(&operation))
            result = builder.create<mlir::arith::XOrIOp>(location, left, right);
        else
            return fail(operation, "unsupported native device-function binary operation");
        scalars[operation.getResult(0)] = result;
        return mlir::success();
    }

    mlir::LogicalResult cast(mlir::Operation &operation) {
        mlir::Value input;
        if (mlir::failed(value(operation.getOperand(0), input, operation)))
            return mlir::failure();
        mlir::Type type = operation.getResult(0).getType();
        if (!input.getType().isSignlessInteger() || !type.isSignlessInteger())
            return fail(operation, "native device-function casts must be integer");
        mlir::Value result;
        if (mlir::isa<mlir::LLVM::ZExtOp>(&operation))
            result = builder.create<mlir::arith::ExtUIOp>(location, type, input);
        else if (mlir::isa<mlir::LLVM::SExtOp>(&operation))
            result = builder.create<mlir::arith::ExtSIOp>(location, type, input);
        else
            result = builder.create<mlir::arith::TruncIOp>(location, type, input);
        scalars[operation.getResult(0)] = result;
        return mlir::success();
    }

    mlir::LogicalResult compare(mlir::LLVM::ICmpOp comparison) {
        mlir::Value left, right;
        if (mlir::failed(value(comparison.getOperand(0), left, *comparison)) ||
            mlir::failed(value(comparison.getOperand(1), right, *comparison)))
            return mlir::failure();
        mlir::arith::CmpIPredicate predicate;
        switch (comparison.getPredicate()) {
        case mlir::LLVM::ICmpPredicate::eq: predicate = mlir::arith::CmpIPredicate::eq; break;
        case mlir::LLVM::ICmpPredicate::ne: predicate = mlir::arith::CmpIPredicate::ne; break;
        case mlir::LLVM::ICmpPredicate::slt: predicate = mlir::arith::CmpIPredicate::slt; break;
        case mlir::LLVM::ICmpPredicate::sle: predicate = mlir::arith::CmpIPredicate::sle; break;
        case mlir::LLVM::ICmpPredicate::sgt: predicate = mlir::arith::CmpIPredicate::sgt; break;
        case mlir::LLVM::ICmpPredicate::sge: predicate = mlir::arith::CmpIPredicate::sge; break;
        case mlir::LLVM::ICmpPredicate::ult: predicate = mlir::arith::CmpIPredicate::ult; break;
        case mlir::LLVM::ICmpPredicate::ule: predicate = mlir::arith::CmpIPredicate::ule; break;
        case mlir::LLVM::ICmpPredicate::ugt: predicate = mlir::arith::CmpIPredicate::ugt; break;
        case mlir::LLVM::ICmpPredicate::uge: predicate = mlir::arith::CmpIPredicate::uge; break;
        default: return fail(*comparison, "unsupported native call comparison");
        }
        scalars[comparison.getResult()] =
            builder.create<mlir::arith::CmpIOp>(location, predicate, left, right);
        return mlir::success();
    }

    template <typename Operands>
    mlir::LogicalResult branchOperands(Operands operands, mlir::Operation &operation,
                                       llvm::SmallVector<mlir::Value> &mapped) {
        for (mlir::Value operand : operands) {
            mlir::Value mappedValue;
            if (mlir::failed(value(operand, mappedValue, operation)))
                return mlir::failure();
            mapped.push_back(mappedValue);
        }
        return mlir::success();
    }

    mlir::LogicalResult branch(mlir::LLVM::BrOp original) {
        if (original->getNextNode())
            return fail(*original, "native device branch must terminate its block");
        llvm::SmallVector<mlir::Value> operands;
        if (mlir::failed(branchOperands(original.getDestOperands(), *original, operands)))
            return mlir::failure();
        builder.create<mlir::cf::BranchOp>(location, blocks[original.getDest()], operands);
        return mlir::success();
    }

    mlir::LogicalResult branch(mlir::LLVM::CondBrOp original) {
        if (original->getNextNode())
            return fail(*original, "native device conditional branch must terminate its block");
        mlir::Value condition;
        llvm::SmallVector<mlir::Value> trueOperands, falseOperands;
        if (mlir::failed(value(original.getOperand(0), condition, *original)) ||
            !condition.getType().isSignlessInteger(1) ||
            mlir::failed(branchOperands(original.getTrueDestOperands(), *original, trueOperands)) ||
            mlir::failed(branchOperands(original.getFalseDestOperands(), *original, falseOperands)))
            return fail(*original, "unsupported native device conditional branch");
        builder.create<mlir::cf::CondBranchOp>(location, condition,
                                               blocks[original.getTrueDest()], trueOperands,
                                               blocks[original.getFalseDest()], falseOperands);
        return mlir::success();
    }

    mlir::LogicalResult lower(mlir::Operation &operation) {
        if (auto constant = mlir::dyn_cast<mlir::LLVM::ConstantOp>(&operation)) {
            auto value = mlir::dyn_cast<mlir::TypedAttr>(constant.getValue());
            if (!value || !scalar(constant.getType()))
                return fail(operation, "unsupported native device-function constant");
            scalars[constant.getResult()] = builder.create<mlir::arith::ConstantOp>(location, value);
            return mlir::success();
        }
        if (mlir::isa<mlir::LLVM::AddOp, mlir::LLVM::SubOp, mlir::LLVM::MulOp,
                      mlir::LLVM::FAddOp, mlir::LLVM::FSubOp, mlir::LLVM::FMulOp,
                      mlir::LLVM::FDivOp, mlir::LLVM::SDivOp, mlir::LLVM::ShlOp,
                      mlir::LLVM::AndOp, mlir::LLVM::OrOp, mlir::LLVM::XOrOp>(&operation))
            return binary(operation);
        if (mlir::isa<mlir::LLVM::ZExtOp, mlir::LLVM::SExtOp, mlir::LLVM::TruncOp>(&operation))
            return cast(operation);
        if (auto comparison = mlir::dyn_cast<mlir::LLVM::ICmpOp>(&operation))
            return compare(comparison);
        if (mlir::isa<mlir::LLVM::SelectOp>(&operation)) {
            mlir::Value condition, whenTrue, whenFalse;
            if (mlir::failed(value(operation.getOperand(0), condition, operation)) ||
                mlir::failed(value(operation.getOperand(1), whenTrue, operation)) ||
                mlir::failed(value(operation.getOperand(2), whenFalse, operation)) ||
                !condition.getType().isSignlessInteger(1) || whenTrue.getType() != whenFalse.getType())
                return fail(operation, "unsupported native device-function select");
            scalars[operation.getResult(0)] = builder.create<mlir::arith::SelectOp>(
                location, condition, whenTrue, whenFalse);
            return mlir::success();
        }
        if (auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(&operation)) {
            auto callee = call.getCallee();
            if (!callee)
                return fail(operation, "indirect native device calls are unsupported");
            llvm::SmallVector<mlir::Value> operands;
            for (mlir::Value operand : call.getOperands()) {
                mlir::Value mapped;
                if (mlir::failed(value(operand, mapped, operation)))
                    return mlir::failure();
                operands.push_back(mapped);
            }
            auto loweredCall = builder.create<mlir::func::CallOp>(
                location, *callee, call->getResultTypes(), operands);
            for (unsigned index = 0; index < call->getNumResults(); ++index)
                scalars[call->getResult(index)] = loweredCall->getResult(index);
            return mlir::success();
        }
        if (auto original = mlir::dyn_cast<mlir::LLVM::BrOp>(&operation))
            return branch(original);
        if (auto original = mlir::dyn_cast<mlir::LLVM::CondBrOp>(&operation))
            return branch(original);
        if (auto result = mlir::dyn_cast<mlir::LLVM::ReturnOp>(&operation)) {
            llvm::SmallVector<mlir::Value> values;
            for (mlir::Value operand : result.getOperands()) {
                mlir::Value mapped;
                if (mlir::failed(value(operand, mapped, operation)))
                    return mlir::failure();
                values.push_back(mapped);
            }
            builder.create<mlir::func::ReturnOp>(location, values);
            return mlir::success();
        }
        return fail(operation, "unsupported native device-function instruction");
    }

    mlir::LLVM::LLVMFuncOp function;
    mlir::OpBuilder builder;
    mlir::Location location;
    mlir::func::FuncOp lowered;
    llvm::DenseMap<mlir::Value, mlir::Value> scalars;
    llvm::DenseMap<mlir::Block *, mlir::Block *> blocks;
};
} // namespace

mlir::LogicalResult lowerScalarDeviceFunction(mlir::LLVM::LLVMFuncOp function) {
    return ScalarDeviceFunction(function).run();
}
