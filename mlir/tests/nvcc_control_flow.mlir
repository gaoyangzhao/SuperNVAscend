#loop_unroll = #llvm.loop_unroll<disable = true>
#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#loop_annotation = #llvm.loop_annotation<unroll = #loop_unroll, mustProgress = true>
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_type_desc2 = #llvm.tbaa_type_desc<id = "long", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc2, access_type = #tbaa_type_desc2, offset = 0>
#tbaa_type_desc3 = #llvm.tbaa_type_desc<id = "_ZTS13SuperCudaDim3", members = {<#tbaa_type_desc1, 0>, <#tbaa_type_desc1, 4>, <#tbaa_type_desc1, 8>}>
#tbaa_tag1 = #llvm.tbaa_tag<base_type = #tbaa_type_desc3, access_type = #tbaa_type_desc1, offset = 0>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i128, dense<128> : vector<2xi64>>, #dlti.dl_entry<i1, dense<8> : vector<2xi64>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>, #dlti.dl_entry<i64, dense<64> : vector<2xi64>>, #dlti.dl_entry<f128, dense<128> : vector<2xi64>>, #dlti.dl_entry<f16, dense<16> : vector<2xi64>>, #dlti.dl_entry<f64, dense<64> : vector<2xi64>>, #dlti.dl_entry<i16, dense<16> : vector<2xi64>>, #dlti.dl_entry<i32, dense<32> : vector<2xi64>>, #dlti.dl_entry<i8, dense<8> : vector<2xi64>>, #dlti.dl_entry<"dlti.endianness", "little">>} {
  llvm.mlir.global external local_unnamed_addr @blockIdx() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.mlir.global external local_unnamed_addr @blockDim() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.mlir.global external local_unnamed_addr @threadIdx() {addr_space = 1 : i32, alignment = 4 : i64, dso_local} : !llvm.struct<"struct.SuperCudaDim3", (i32, i32, i32)>
  llvm.func local_unnamed_addr @ConditionalScaleKernel(%arg0: !llvm.ptr {llvm.nocapture, llvm.noundef, llvm.readonly}, %arg1: !llvm.ptr {llvm.noundef}, %arg2: i64 {llvm.noundef}, %arg3: i64 {llvm.noundef}) attributes {frame_pointer = #llvm.framePointerKind<all>, no_unwind, passthrough = ["mustprogress", "nofree", "norecurse", ["min-legal-vector-width", "0"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_70"]], target_cpu = "sm_70", target_features = #llvm.target_features<["+ptx32", "+sm_70"]>} {
    %0 = llvm.mlir.addressof @blockIdx : !llvm.ptr<1>
    %1 = llvm.addrspacecast %0 : !llvm.ptr<1> to !llvm.ptr
    %2 = llvm.mlir.addressof @blockDim : !llvm.ptr<1>
    %3 = llvm.addrspacecast %2 : !llvm.ptr<1> to !llvm.ptr
    %4 = llvm.mlir.addressof @threadIdx : !llvm.ptr<1>
    %5 = llvm.addrspacecast %4 : !llvm.ptr<1> to !llvm.ptr
    %6 = llvm.mlir.constant(1 : i64) : i64
    %7 = llvm.mlir.constant(0 : i64) : i64
    %8 = llvm.load %1 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %9 = llvm.load %3 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %10 = llvm.mul %9, %8 : i32
    %11 = llvm.load %5 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %12 = llvm.add %10, %11 : i32
    %13 = llvm.zext %12 : i32 to i64
    %14 = llvm.icmp "ult" %13, %arg3 : i64
    llvm.cond_br %14, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %15 = llvm.getelementptr inbounds %arg0[%13] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %16 = llvm.load %15 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr -> i64
    %17 = llvm.and %16, %6  : i64
    %18 = llvm.icmp "eq" %17, %7 : i64
    %19 = llvm.mul %16, %arg2 : i64
    %20 = llvm.add %16, %arg2 : i64
    %21 = llvm.select %18, %20, %19 : i1, i64
    %22 = llvm.getelementptr inbounds %arg1[%13] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store volatile %21, %22 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func local_unnamed_addr @LoopSumKernel(%arg0: !llvm.ptr {llvm.noundef}, %arg1: !llvm.ptr {llvm.nocapture, llvm.noundef, llvm.writeonly}, %arg2: i64 {llvm.noundef}) attributes {frame_pointer = #llvm.framePointerKind<all>, no_unwind, passthrough = ["mustprogress", "nofree", "norecurse", ["min-legal-vector-width", "0"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_70"]], target_cpu = "sm_70", target_features = #llvm.target_features<["+ptx32", "+sm_70"]>} {
    %0 = llvm.mlir.addressof @blockIdx : !llvm.ptr<1>
    %1 = llvm.addrspacecast %0 : !llvm.ptr<1> to !llvm.ptr
    %2 = llvm.mlir.addressof @blockDim : !llvm.ptr<1>
    %3 = llvm.addrspacecast %2 : !llvm.ptr<1> to !llvm.ptr
    %4 = llvm.mlir.addressof @threadIdx : !llvm.ptr<1>
    %5 = llvm.addrspacecast %4 : !llvm.ptr<1> to !llvm.ptr
    %6 = llvm.mlir.constant(0 : i64) : i64
    %7 = llvm.mlir.constant(1 : i64) : i64
    %8 = llvm.load %1 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %9 = llvm.load %3 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %10 = llvm.mul %9, %8 : i32
    %11 = llvm.load %5 {alignment = 4 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i32
    %12 = llvm.add %10, %11 : i32
    %13 = llvm.icmp "eq" %arg2, %6 : i64
    llvm.cond_br %13, ^bb2(%6 : i64), ^bb1
  ^bb1:  // pred: ^bb0
    %14 = llvm.zext %12 : i32 to i64
    %15 = llvm.getelementptr inbounds %arg0[%14] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.br ^bb3(%6, %6 : i64, i64)
  ^bb2(%16: i64):  // 2 preds: ^bb0, ^bb3
    %17 = llvm.zext %12 : i32 to i64
    %18 = llvm.getelementptr inbounds %arg1[%17] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %16, %18 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr
    llvm.return
  ^bb3(%19: i64, %20: i64):  // 2 preds: ^bb1, ^bb3
    %21 = llvm.load volatile %15 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr -> i64
    %22 = llvm.add %19, %20 : i64
    %23 = llvm.add %22, %21 : i64
    %24 = llvm.add %19, %7 overflow<nuw> : i64
    %25 = llvm.icmp "eq" %24, %arg2 : i64
    llvm.cond_br %25, ^bb2(%23 : i64), ^bb3(%24, %23 : i64, i64) {loop_annotation = #loop_annotation}
  }
}
