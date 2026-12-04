#include "ops/gated_residual/norm_combine/launch.cuh"
#include "ops/gated_residual/norm_combine/rtx5090/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
constexpr int kDisjointMaterializeStart = 2304;
constexpr int kDisjointMaterializeEnd   = 3840;
constexpr int kInPlaceMaterializeStart  = 2280;
constexpr int kInPlaceMaterializeEnd    = 4608;

// Every H=2048 norm uses the single 256-thread reduction tree (kVectors=256, 1 uint4/thread),
// preserving exact BF16 normalization boundaries across prefill windows (chunk invariance)
// while triggering PDL dependents (e.g. hc_mix) on exit.
template <Form Kind>
Launch select_combine_norm(Operands o) {
    const bool in_place = o.input == o.residual;
    const bool materialize =
        in_place ? o.columns >= kInPlaceMaterializeStart && o.columns <= kInPlaceMaterializeEnd
                 : o.columns >= kDisjointMaterializeStart && o.columns <= kDisjointMaterializeEnd;
    return materialize ? launch_materialized_norm<2048, Kind, 256, 8>
                       : launch_norm_rows<2048, Kind, 256, 8, false, false, true>;
}

Launch select_implementation(Form form, Operands o) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm_rows<2048, Form::ExpandNorm, 256, 8, false, false, true>;
    case Form::GroupedNorm:
        return launch_norm_rows<2048, Form::GroupedNorm, 256, 8, false, false, true>;
    case Form::Combine:
        return launch_combine<2048, Form::Combine, 256, true>;
    case Form::CombineNorm:
        return select_combine_norm<Form::CombineNorm>(o);
    case Form::AddNorm:
        return select_combine_norm<Form::AddNorm>(o);
    }
    throw std::logic_error("gated residual: invalid form");
}

} // namespace

void launch_h2048(Form form, Operands operands, CudaExecutionView execution) {
    select_implementation(form, operands)(operands, execution);
}
} // namespace ninfer::ops::detail::hc
