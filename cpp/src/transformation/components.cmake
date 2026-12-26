proofline_primitives(transformation discovery precision monoids compiler)
proofline_service(transformation advice HEADERS include/proofline/transformation/waterfall.hpp)
proofline_service(transformation alternatives HEADERS include/proofline/transformation/projections.hpp)
proofline_service(transformation assessment)
proofline_service(transformation attention_pattern)
proofline_service(transformation blueprint)
proofline_service(transformation canonical SOURCES src/transformation/canonical_cost.cpp)
proofline_service(transformation checkpoints)
proofline_service(transformation dispatch_source NO_BINDING)
proofline_service(transformation edit_policy)
proofline_service(transformation equality SOURCES src/transformation/equivalence.cpp)
proofline_service(transformation fx_partition)
proofline_service(transformation gguf_advice)
proofline_service(transformation gradient_advice)
proofline_service(transformation identities)
proofline_service(transformation layout_study)
proofline_service(transformation op_coverage)
proofline_service(transformation partition NO_BINDING)
proofline_service(transformation persistence)
proofline_service(transformation precision_noise)
proofline_service(transformation precision_selection)
proofline_service(transformation primals SOURCES src/transformation/adjoints.cpp)
proofline_service(transformation projection_study)
proofline_service(transformation replay)
proofline_service(transformation retention)
proofline_service(transformation rewrites)
proofline_service(transformation scans)
proofline_service(transformation selection)
proofline_service(transformation specialization)
proofline_service(transformation step_bounds)
proofline_service(transformation tensor_launch NO_BINDING)
proofline_service(transformation tensor_ir NO_BINDING
  SOURCES src/transformation/tensor_inline.cpp src/transformation/tensor_views.cpp
          src/transformation/standard_pattern.cpp src/transformation/rotary_pattern.cpp
  HEADERS include/proofline/transformation/standard_pattern.hpp
          include/proofline/transformation/rotary_pattern.hpp)
proofline_service(transformation machine_plan NO_BINDING
  SOURCES src/transformation/machine_gemm.cpp src/transformation/machine_dispatch.cpp
          src/transformation/machine_chain.cpp src/transformation/machine_memory.cpp)
proofline_service(transformation graph_fusion NO_BINDING
  SOURCES src/transformation/graph_fusion_kernels.cpp src/transformation/graph_fusion_binding.cpp
          src/transformation/graph_fusion_sequence.cpp
          src/transformation/graph_fusion_deploy.cpp src/transformation/graph_fusion_composition.cpp
          src/transformation/graph_fusion_cost.cpp
          src/transformation/projection_cost.cpp src/transformation/graph_fusion_patterns.cpp
          src/transformation/graph_fusion_rotary_plan.cpp
          src/transformation/graph_fusion_runtime.cpp src/transformation/graph_fusion_source.cpp
          src/transformation/graph_fusion_rotary.cpp)
proofline_service(transformation train_memory NO_BINDING
  SOURCES src/transformation/train_schedule.cpp src/transformation/train_retention.cpp
          src/transformation/train_regions.cpp src/transformation/train_chain.cpp
          src/transformation/train_planning.cpp)

target_sources(proofline_kernel
  PRIVATE
    src/transformation/deployment.cpp
    src/transformation/deployment_analysis.cpp
    src/transformation/deployment_policy.cpp
    src/transformation/deployment_context.cpp
    src/transformation/deployment_portfolio.cpp
    src/transformation/deployment_claims.cpp
    src/transformation/deployment_selection.cpp
    src/transformation/dispatch_regions.cpp
    src/transformation/dispatch_codegen.cpp
    src/transformation/dispatch_runtime.cpp
    src/transformation/dispatch_specialization.cpp
    src/transformation/replay_candidates.cpp
    src/transformation/forward_replay.cpp
    src/transformation/capture_indices.cpp
    src/transformation/train_timeline.cpp
    src/transformation/source_syntax.cpp
    src/transformation/products.cpp
    src/transformation/ssa_source.cpp
    src/transformation/standard_ops.cpp
    src/transformation/standard_cost.cpp
    src/transformation/standard_cost_deploy.cpp
    src/transformation/weights.cpp
    src/transformation/frozen.cpp
    src/transformation/frozen_fold.cpp
    src/transformation/frozen_merge.cpp
    src/transformation/frozen_pack.cpp
    src/transformation/weight_fold.cpp
    src/transformation/weight_merge.cpp
    src/transformation/weight_pack.cpp
    src/transformation/demand.cpp
    src/transformation/demand_plan.cpp
    src/transformation/demand_cost.cpp
    src/transformation/demand_rows.cpp
    src/transformation/demand_attention.cpp
    src/transformation/demand_attention_cost.cpp
    src/transformation/row_stream.cpp
    src/transformation/decode.cpp
    src/transformation/decode_loop.cpp
    src/transformation/decode_cost.cpp
    src/transformation/decode_graph.cpp
    src/transformation/decode_prefix.cpp
    src/transformation/spatial.cpp
    src/transformation/spatial_analysis.cpp
    src/transformation/spatial_plan.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/transformation/deployment.hpp
    include/proofline/transformation/deployment_analysis.hpp
    include/proofline/transformation/deployment_format.hpp
    include/proofline/transformation/deployment_choices.hpp
    include/proofline/transformation/demand.hpp
    include/proofline/transformation/frozen.hpp
    include/proofline/transformation/products.hpp
    include/proofline/transformation/decode.hpp
    include/proofline/transformation/spatial.hpp)
foreach(suite IN ITEMS standard_ops ssa_source demand source_selection graph_fusion_composition
                       graph_fusion_lowering)
  proofline_check(transformation transformation ${suite})
endforeach()
