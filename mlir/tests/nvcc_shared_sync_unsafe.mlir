module {
  llvm.func @SuperCudaSyncThreads()
  llvm.func @UnsafeBarrierKernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
    %0 = llvm.mlir.constant(0 : i64) : i64
    %1 = llvm.getelementptr %arg0[%0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %2 = llvm.load %1 : !llvm.ptr -> i64
    llvm.call @SuperCudaSyncThreads() : () -> ()
    %3 = llvm.getelementptr %arg1[%0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %2, %3 : i64, !llvm.ptr
    llvm.return
  }
}
