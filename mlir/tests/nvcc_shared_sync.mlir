#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_type_desc2 = #llvm.tbaa_type_desc<id = "long", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc2, access_type = #tbaa_type_desc2, offset = 0>
#tbaa_type_desc3 = #llvm.tbaa_type_desc<id = "_ZTS13SuperCudaDim3", members = {<#tbaa_type_desc1, 0>, <#tbaa_type_desc1, 4>, <#tbaa_type_desc1, 8>}>
#tbaa_tag1 = #llvm.tbaa_tag<base_type = #tbaa_type_desc3, access_type = #tbaa_type_desc1, offset = 0>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi64>>, #dlti.dl_entry<f128, dense<128> : vector<2xi64>>, #dlti.dl_entry<f16, dense<16> : vector<2xi64>>, #dlti.dl_entry<i32, dense<32> : vector<2xi64>>, #dlti.dl_entry<i16, dense<16> : vector<2xi64>>, #dlti.dl_entry<i8, dense<8> : vector<2xi64>>, #dlti.dl_entry<i1, dense<8> : vector<2xi64>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>, #dlti.dl_entry<i128, dense<128> : vector<2xi64>>, #dlti.dl_entry<i64, dense<64> : vector<2xi64>>, #dlti.dl_entry<"dlti.endianness", "little">>} {
  llvm.mlir.global internal unnamed_addr @_ZZ19SharedReverseKernelE4tile(dense<0> : tensor<8xi64>) {addr_space = 1 : i32, alignment = 8 : i64, dso_local} : !llvm.array<8 x i64>
  llvm.mlir.global external local_unnamed_addr @threadIdx() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.mlir.global external local_unnamed_addr @blockIdx() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.mlir.global external local_unnamed_addr @blockDim() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.func local_unnamed_addr @SharedReverseKernel(%arg0: !llvm.ptr {llvm.nocapture, llvm.noundef, llvm.readonly}, %arg1: !llvm.ptr {llvm.nocapture, llvm.noundef, llvm.writeonly}) attributes {convergent, frame_pointer = #llvm.framePointerKind<all>, no_unwind, passthrough = ["mustprogress", "norecurse", ["min-legal-vector-width", "0"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_70"]], target_cpu = "sm_70", target_features = #llvm.target_features<["+ptx32", "+sm_70"]>} {
    %0 = llvm.mlir.addressof @threadIdx : !llvm.ptr<1>
    %1 = llvm.addrspacecast %0 : !llvm.ptr<1> to !llvm.ptr
    %2 = llvm.mlir.addressof @blockIdx : !llvm.ptr<1>
    %3 = llvm.addrspacecast %2 : !llvm.ptr<1> to !llvm.ptr
    %4 = llvm.mlir.addressof @blockDim : !llvm.ptr<1>
    %5 = llvm.addrspacecast %4 : !llvm.ptr<1> to !llvm.ptr
    %6 = llvm.mlir.constant(1 : i64) : i64
    %7 = llvm.mlir.constant(0 : i64) : i64
    %8 = llvm.mlir.constant(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
    %9 = llvm.mlir.addressof @_ZZ19SharedReverseKernelE4tile : !llvm.ptr<1>
    %10 = llvm.mlir.constant(-1 : i32) : i32
    %11 = llvm.load %1 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %12 = llvm.zext %11 : i32 to i64
    %13 = llvm.load %3 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %14 = llvm.load %5 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %15 = llvm.mul %14, %13 : i32
    %16 = llvm.zext %15 : i32 to i64
    %17 = llvm.add %16, %12 overflow<nsw, nuw> : i64
    %18 = llvm.getelementptr inbounds %arg0[%17] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %19 = llvm.load %18 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr -> i64
    %20 = llvm.add %19, %6 : i64
    %21 = llvm.getelementptr inbounds %9[%7, %12] : (!llvm.ptr<1>, i64, i64) -> !llvm.ptr<1>, !llvm.array<8 x i64>
    %22 = llvm.addrspacecast %21 : !llvm.ptr<1> to !llvm.ptr<3>
    llvm.store %20, %22 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr<3>
    llvm.call @SuperCudaSyncThreads() : () -> ()
    %23 = llvm.load %5 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %24 = llvm.add %23, %10 : i32
    %25 = llvm.zext %24 : i32 to i64
    %26 = llvm.sub %25, %12 overflow<nsw> : i64
    %27 = llvm.getelementptr inbounds %9[%7, %26] : (!llvm.ptr<1>, i64, i64) -> !llvm.ptr<1>, !llvm.array<8 x i64>
    %28 = llvm.addrspacecast %27 : !llvm.ptr<1> to !llvm.ptr<3>
    %29 = llvm.load %28 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr<3> -> i64
    %30 = llvm.shl %29, %6 : i64
    %31 = llvm.getelementptr inbounds %arg1[%17] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %30, %31 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr
    llvm.return
  }
  llvm.func local_unnamed_addr @SuperCudaSyncThreads() attributes {convergent, frame_pointer = #llvm.framePointerKind<all>, no_unwind, passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_70"]], target_cpu = "sm_70", target_features = #llvm.target_features<["+ptx32", "+sm_70"]>}
}
