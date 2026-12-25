#loop_unroll = #llvm.loop_unroll<disable = true>
#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#loop_annotation = #llvm.loop_annotation<unroll = #loop_unroll, mustProgress = true>
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "any pointer", members = {<#tbaa_type_desc, 0>}>
#tbaa_type_desc2 = #llvm.tbaa_type_desc<id = "long", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc2, access_type = #tbaa_type_desc2, offset = 0>
#tbaa_type_desc3 = #llvm.tbaa_type_desc<id = "_ZTS20PackedReductionParam", members = {<#tbaa_type_desc1, 0>, <#tbaa_type_desc1, 8>, <#tbaa_type_desc2, 16>}>
#tbaa_tag1 = #llvm.tbaa_tag<base_type = #tbaa_type_desc3, access_type = #tbaa_type_desc2, offset = 16>
#tbaa_tag2 = #llvm.tbaa_tag<base_type = #tbaa_type_desc3, access_type = #tbaa_type_desc1, offset = 0>
#tbaa_tag3 = #llvm.tbaa_tag<base_type = #tbaa_type_desc3, access_type = #tbaa_type_desc1, offset = 8>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi64>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>, #dlti.dl_entry<i128, dense<128> : vector<2xi64>>, #dlti.dl_entry<i64, dense<64> : vector<2xi64>>, #dlti.dl_entry<f128, dense<128> : vector<2xi64>>, #dlti.dl_entry<f64, dense<64> : vector<2xi64>>, #dlti.dl_entry<f16, dense<16> : vector<2xi64>>, #dlti.dl_entry<i32, dense<32> : vector<2xi64>>, #dlti.dl_entry<i16, dense<16> : vector<2xi64>>, #dlti.dl_entry<i8, dense<8> : vector<2xi64>>, #dlti.dl_entry<"dlti.endianness", "little">>} {
  llvm.func local_unnamed_addr @PackedReductionKernel(%arg0: !llvm.ptr {llvm.align = 16 : i64, llvm.byval = !llvm.struct<"struct.PackedReductionParam", (ptr, ptr, i64, array<8 x i8>)>, llvm.nocapture, llvm.noundef, llvm.readonly}) attributes {frame_pointer = #llvm.framePointerKind<all>, no_unwind, passthrough = ["mustprogress", "nofree", "norecurse", ["min-legal-vector-width", "0"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_70"]], target_cpu = "sm_70", target_features = #llvm.target_features<["+ptx32", "+sm_70"]>} {
    %0 = llvm.mlir.constant(0 : i64) : i64
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(1 : i64) : i64
    %4 = llvm.mlir.constant(1 : i32) : i32
    %5 = llvm.getelementptr inbounds %arg0[%0, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<"struct.PackedReductionParam", (ptr, ptr, i64, array<8 x i8>)>
    %6 = llvm.load %5 {alignment = 16 : i64, tbaa = [#tbaa_tag1]} : !llvm.ptr -> i64
    %7 = llvm.icmp "eq" %6, %0 : i64
    llvm.cond_br %7, ^bb2(%0, %0 : i64, i64), ^bb1
  ^bb1:  // pred: ^bb0
    %8 = llvm.getelementptr inbounds %arg0[%0, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<"struct.PackedReductionParam", (ptr, ptr, i64, array<8 x i8>)>
    %9 = llvm.load %8 {alignment = 16 : i64, tbaa = [#tbaa_tag2]} : !llvm.ptr -> !llvm.ptr
    llvm.br ^bb3(%0, %0, %0 : i64, i64, i64)
  ^bb2(%10: i64, %11: i64):  // 2 preds: ^bb0, ^bb3
    %12 = llvm.getelementptr inbounds %arg0[%0, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<"struct.PackedReductionParam", (ptr, ptr, i64, array<8 x i8>)>
    %13 = llvm.load %12 {alignment = 8 : i64, tbaa = [#tbaa_tag3]} : !llvm.ptr -> !llvm.ptr
    llvm.store volatile %11, %13 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr
    %14 = llvm.getelementptr inbounds %13[%3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store volatile %10, %14 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : i64, !llvm.ptr
    llvm.return
  ^bb3(%15: i64, %16: i64, %17: i64):  // 2 preds: ^bb1, ^bb3
    %18 = llvm.shl %17, %3 : i64
    %19 = llvm.getelementptr inbounds %9[%18] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %20 = llvm.load volatile %19 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr -> i64
    %21 = llvm.or %18, %3  : i64
    %22 = llvm.getelementptr inbounds %9[%21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %23 = llvm.load volatile %22 {alignment = 8 : i64, tbaa = [#tbaa_tag]} : !llvm.ptr -> i64
    %24 = llvm.add %20, %15 : i64
    %25 = llvm.add %23, %16 : i64
    %26 = llvm.add %17, %3 overflow<nuw> : i64
    %27 = llvm.icmp "eq" %26, %6 : i64
    llvm.cond_br %27, ^bb2(%25, %24 : i64, i64), ^bb3(%24, %25, %26 : i64, i64, i64) {loop_annotation = #loop_annotation}
  }
}
