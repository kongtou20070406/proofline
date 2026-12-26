proofline_service(semantics access)
proofline_service(semantics region)
proofline_service(semantics python_index NO_BINDING
  SOURCES src/semantics/python/syntax.cpp src/semantics/python/catalog.cpp
  HEADERS include/proofline/semantics/python/syntax.hpp include/proofline/semantics/python/catalog.hpp)
proofline_service(semantics python_lowering NO_BINDING
  SOURCES src/semantics/python_members.cpp src/semantics/python_operators.cpp
  HEADERS include/proofline/semantics/python/operators.hpp
          include/proofline/semantics/python/arguments.hpp)
proofline_service(semantics dimension NO_BINDING)
proofline_service(semantics tensor_facts NO_BINDING SOURCES src/semantics/tensor_factories.cpp)
proofline_service(semantics linkage NO_BINDING
  SOURCES src/semantics/link_workload.cpp src/semantics/selection_facts.cpp
          src/semantics/value_domains.cpp
          src/semantics/refinement.cpp src/semantics/refinement_predicates.cpp
          src/semantics/refinement_transfer.cpp src/semantics/refinement_strides.cpp
  HEADERS include/proofline/semantics/refinement.hpp)
proofline_check(semantics semantics source_refinement)
proofline_check(semantics semantics module_catalog)
proofline_check(semantics semantics operator_contracts)
target_sources(proofline_kernel
  PRIVATE src/semantics/source_map.cpp src/semantics/semantic_program.cpp
    src/semantics/computation.cpp
    src/semantics/catalog.cpp
    src/semantics/constructors.cpp
    src/semantics/literals.cpp
    src/semantics/normalization.cpp
    src/semantics/interchange.cpp
    src/semantics/module_catalog.cpp
    src/semantics/operators.cpp
    src/semantics/projection.cpp
    src/semantics/construction.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/semantics/computation.hpp
    include/proofline/semantics/call_arguments.hpp
    include/proofline/semantics/module_path.hpp
    include/proofline/semantics/value_kind.hpp
    include/proofline/semantics/entry_signature.hpp
    include/proofline/semantics/catalog.hpp
    include/proofline/semantics/literals.hpp
    include/proofline/semantics/normalization.hpp
    include/proofline/semantics/interchange.hpp
    include/proofline/semantics/operators.hpp
    include/proofline/semantics/projection.hpp
    include/proofline/semantics/construction.hpp
    include/proofline/semantics/selection.hpp
    include/proofline/semantics/placement.hpp
    include/proofline/semantics/source_span.hpp
    include/proofline/semantics/source_map.hpp
    include/proofline/semantics/semantic_program.hpp)
