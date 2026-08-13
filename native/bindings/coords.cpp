#include "bindings/registrations.h"

#include "bindings/array_arg.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>

#include <stdexcept>
#include <string>

#include "features/coordinates/api.h"

namespace mlx_lattice::bindings {

using namespace nb::literals;

namespace {

VoxelReduceOp voxel_reduce_from_name(const std::string& name) {
    if (name == "sum") {
        return VoxelReduceOp::Sum;
    }
    if (name == "mean") {
        return VoxelReduceOp::Mean;
    }
    throw std::invalid_argument("voxel reduction must be 'sum' or 'mean'.");
}

PointVoxelInterpolationOp interpolation_from_name(const std::string& name) {
    if (name == "nearest") {
        return PointVoxelInterpolationOp::Nearest;
    }
    if (name == "linear") {
        return PointVoxelInterpolationOp::Linear;
    }
    throw std::invalid_argument(
        "point-voxel interpolation must be 'nearest' or 'linear'."
    );
}

SparseJoinOp sparse_join_from_name(const std::string& name) {
    if (name == "inner") {
        return SparseJoinOp::Inner;
    }
    if (name == "left") {
        return SparseJoinOp::Left;
    }
    if (name == "right") {
        return SparseJoinOp::Right;
    }
    if (name == "outer") {
        return SparseJoinOp::Outer;
    }
    throw std::invalid_argument(
        "sparse join must be 'inner', 'left', 'right', or 'outer'."
    );
}

nb::tuple relation_tuple(const NativeKernelRelation& relation) {
    return nb::make_tuple(
        relation.in_rows,
        relation.out_rows,
        relation.kernel_ids,
        relation.output_row_offsets,
        relation.out_coords,
        relation.counts,
        relation.in_row_offsets,
        relation.in_edge_ids,
        relation.kernel_row_offsets,
        relation.kernel_edge_ids
    );
}

nb::tuple neighbor_tuple(const NativeNeighborRelation& relation) {
    return nb::make_tuple(
        relation.query_rows,
        relation.source_rows,
        relation.neighbor_ids,
        relation.distances,
        relation.row_offsets,
        relation.counts
    );
}

nb::tuple implicit_gemm_view_tuple(const NativeRelationImplicitGemmView& view) {
    return nb::make_tuple(view.out_in_map, view.row_masks);
}

nb::tuple coord_set_tuple(const NativeCoordSet& result) {
    return nb::make_tuple(result.coords, result.count);
}

nb::tuple quantization_tuple(const NativeSparseQuantization& result) {
    return nb::make_tuple(
        result.coords, result.active_rows, result.inverse_rows, result.counts
    );
}

nb::tuple point_voxel_map_tuple(const NativePointVoxelMap& result) {
    return nb::make_tuple(result.rows, result.weights);
}

nb::tuple sparse_alignment_tuple(const NativeSparseAlignment& result) {
    return nb::make_tuple(
        result.coords, result.active_rows, result.lhs_rows, result.rhs_rows
    );
}

} // namespace

void register_coords(nb::module_& module) {
    module.def(
        "downsample_coords",
        [](nb::handle coords, Triple stride) {
            return coord_set_tuple(
                downsample_coords(array_arg(coords, "coords"), stride)
            );
        },
        "coords"_a,
        "stride"_a,
        nb::sig(
            "def downsample_coords(coords: mlx.core.array, "
            "stride: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array]"
        ),
        "Downsample sparse coordinates."
    );
    module.def(
        "union_coords",
        [](nb::handle lhs, nb::handle rhs) {
            return coord_set_tuple(
                union_coords(array_arg(lhs, "lhs"), array_arg(rhs, "rhs"))
            );
        },
        "lhs"_a,
        "rhs"_a,
        nb::sig(
            "def union_coords(lhs: mlx.core.array, rhs: mlx.core.array) -> "
            "tuple[mlx.core.array, mlx.core.array]"
        ),
        "Return the ordered union of two coordinate arrays."
    );
    module.def(
        "intersection_coords",
        [](nb::handle lhs, nb::handle rhs) {
            return coord_set_tuple(intersection_coords(
                array_arg(lhs, "lhs"), array_arg(rhs, "rhs")
            ));
        },
        "lhs"_a,
        "rhs"_a,
        nb::sig(
            "def intersection_coords(lhs: mlx.core.array, "
            "rhs: mlx.core.array) -> tuple[mlx.core.array, mlx.core.array]"
        ),
        "Return the ordered intersection of two coordinate arrays."
    );
    module.def(
        "lookup_coords",
        [](nb::handle coords, nb::handle queries) {
            return lookup_coords(
                array_arg(coords, "coords"), array_arg(queries, "queries")
            );
        },
        "coords"_a,
        "queries"_a,
        nb::sig(
            "def lookup_coords(coords: mlx.core.array, "
            "queries: mlx.core.array) -> mlx.core.array"
        ),
        "Return row indices of queries in coords, or -1."
    );
    module.def(
        "build_sparse_alignment",
        [](nb::handle lhs_coords,
           nb::handle lhs_active_rows,
           nb::handle rhs_coords,
           nb::handle rhs_active_rows,
           const std::string& join) {
            return sparse_alignment_tuple(build_sparse_alignment(
                array_arg(lhs_coords, "lhs_coords"),
                array_arg(lhs_active_rows, "lhs_active_rows"),
                array_arg(rhs_coords, "rhs_coords"),
                array_arg(rhs_active_rows, "rhs_active_rows"),
                sparse_join_from_name(join)
            ));
        },
        "lhs_coords"_a,
        "lhs_active_rows"_a,
        "rhs_coords"_a,
        "rhs_active_rows"_a,
        "join"_a,
        nb::sig(
            "def build_sparse_alignment(lhs_coords: mlx.core.array, "
            "lhs_active_rows: mlx.core.array, rhs_coords: mlx.core.array, "
            "rhs_active_rows: mlx.core.array, join: str) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a coordinate value alignment for two sparse tensors."
    );
    module.def(
        "morton_codes",
        [](nb::handle coords) {
            return morton_codes(array_arg(coords, "coords"));
        },
        "coords"_a,
        nb::sig("def morton_codes(coords: mlx.core.array) -> mlx.core.array"),
        "Return Gameleon-compatible 3D Morton codes for sparse coordinates."
    );
    module.def(
        "occupancy_downsample",
        [](nb::handle coords, nb::handle active_rows) {
            const auto& result = occupancy_downsample(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows")
            );
            return nb::make_tuple(
                result.coords, result.active_rows, result.occupancy
            );
        },
        "coords"_a,
        "active_rows"_a,
        nb::sig(
            "def occupancy_downsample(coords: mlx.core.array, active_rows: "
            "mlx.core.array) -> tuple[mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Downsample coordinates into parent occupancy codes."
    );
    module.def(
        "occupancy_expand",
        [](nb::handle coords, nb::handle active_rows, nb::handle occupancy) {
            const auto& result = occupancy_expand(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                array_arg(occupancy, "occupancy")
            );
            return nb::make_tuple(
                result.coords,
                result.active_rows,
                result.parent_rows,
                result.child_indices
            );
        },
        "coords"_a,
        "active_rows"_a,
        "occupancy"_a,
        nb::sig(
            "def occupancy_expand(coords: mlx.core.array, active_rows: "
            "mlx.core.array, occupancy: mlx.core.array) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Expand coordinates from parent occupancy codes."
    );
    module.def(
        "child_coords_from_indices",
        [](nb::handle parent_coords, nb::handle child_indices) {
            return child_coords_from_indices(
                array_arg(parent_coords, "parent_coords"),
                array_arg(child_indices, "child_indices")
            );
        },
        "parent_coords"_a,
        "child_indices"_a,
        nb::sig(
            "def child_coords_from_indices(parent_coords: mlx.core.array, "
            "child_indices: mlx.core.array) -> mlx.core.array"
        ),
        "Expand parent coordinates by child indices."
    );
    module.def(
        "sparse_quantize",
        [](nb::handle points,
           nb::handle batch_indices,
           nb::handle active_rows,
           FloatTriple voxel_size,
           FloatTriple origin) {
            return quantization_tuple(sparse_quantize(
                array_arg(points, "points"),
                array_arg(batch_indices, "batch_indices"),
                array_arg(active_rows, "active_rows"),
                QuantizationSpec{voxel_size, origin}
            ));
        },
        "points"_a,
        "batch_indices"_a,
        "active_rows"_a,
        "voxel_size"_a,
        "origin"_a,
        nb::sig(
            "def sparse_quantize(points: mlx.core.array, "
            "batch_indices: mlx.core.array, active_rows: mlx.core.array, "
            "voxel_size: collections.abc.Sequence[float], "
            "origin: collections.abc.Sequence[float]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Quantize dense points into ordered sparse voxel coordinates."
    );
    module.def(
        "voxelize_features",
        [](nb::handle feats,
           nb::handle inverse_rows,
           nb::handle voxel_counts,
           nb::handle active_rows,
           const std::string& reduction) {
            return voxelize_features(
                array_arg(feats, "feats"),
                array_arg(inverse_rows, "inverse_rows"),
                array_arg(voxel_counts, "voxel_counts"),
                array_arg(active_rows, "active_rows"),
                voxel_reduce_from_name(reduction)
            );
        },
        "feats"_a,
        "inverse_rows"_a,
        "voxel_counts"_a,
        "active_rows"_a,
        "reduction"_a,
        nb::sig(
            "def voxelize_features(feats: mlx.core.array, "
            "inverse_rows: mlx.core.array, voxel_counts: mlx.core.array, "
            "active_rows: mlx.core.array, reduction: str) -> mlx.core.array"
        ),
        "Aggregate point features into sparse voxel rows."
    );
    module.def(
        "build_point_voxel_map",
        [](nb::handle points,
           nb::handle batch_indices,
           nb::handle point_active_rows,
           nb::handle voxel_coords,
           nb::handle voxel_active_rows,
           FloatTriple voxel_size,
           FloatTriple origin,
           const std::string& interpolation) {
            return point_voxel_map_tuple(build_point_voxel_map(
                array_arg(points, "points"),
                array_arg(batch_indices, "batch_indices"),
                array_arg(point_active_rows, "point_active_rows"),
                array_arg(voxel_coords, "voxel_coords"),
                array_arg(voxel_active_rows, "voxel_active_rows"),
                QuantizationSpec{voxel_size, origin},
                interpolation_from_name(interpolation)
            ));
        },
        "points"_a,
        "batch_indices"_a,
        "point_active_rows"_a,
        "voxel_coords"_a,
        "voxel_active_rows"_a,
        "voxel_size"_a,
        "origin"_a,
        "interpolation"_a,
        nb::sig(
            "def build_point_voxel_map(points: mlx.core.array, "
            "batch_indices: mlx.core.array, point_active_rows: "
            "mlx.core.array, voxel_coords: mlx.core.array, "
            "voxel_active_rows: mlx.core.array, voxel_size: "
            "collections.abc.Sequence[float], origin: "
            "collections.abc.Sequence[float], interpolation: str) -> "
            "tuple[mlx.core.array, mlx.core.array]"
        ),
        "Build point-to-voxel interpolation rows and weights."
    );
    module.def(
        "interpolate_point_features",
        [](nb::handle voxel_feats, nb::handle rows, nb::handle weights) {
            return interpolate_point_features(
                array_arg(voxel_feats, "voxel_feats"),
                array_arg(rows, "rows"),
                array_arg(weights, "weights")
            );
        },
        "voxel_feats"_a,
        "rows"_a,
        "weights"_a,
        nb::sig(
            "def interpolate_point_features(voxel_feats: mlx.core.array, "
            "rows: mlx.core.array, weights: mlx.core.array) -> "
            "mlx.core.array"
        ),
        "Interpolate sparse voxel features back to point rows."
    );
    module.def(
        "build_kernel_relation",
        [](nb::handle coords,
           nb::handle active_rows,
           Triple kernel_size,
           Triple stride,
           Triple padding,
           Triple dilation) {
            return relation_tuple(build_kernel_relation(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                kernel_size,
                stride,
                padding,
                dilation
            ));
        },
        "coords"_a,
        "active_rows"_a,
        "kernel_size"_a,
        "stride"_a,
        "padding"_a,
        "dilation"_a,
        nb::sig(
            "def build_kernel_relation(coords: mlx.core.array, "
            "active_rows: mlx.core.array, "
            "kernel_size: collections.abc.Sequence[int], "
            "stride: collections.abc.Sequence[int], "
            "padding: collections.abc.Sequence[int], "
            "dilation: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a forward sparse kernel relation."
    );
    module.def(
        "build_generative_relation",
        [](nb::handle coords,
           nb::handle active_rows,
           Triple kernel_size,
           Triple stride) {
            return relation_tuple(build_generative_relation(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                kernel_size,
                stride
            ));
        },
        "coords"_a,
        "active_rows"_a,
        "kernel_size"_a,
        "stride"_a,
        nb::sig(
            "def build_generative_relation(coords: mlx.core.array, "
            "active_rows: mlx.core.array, "
            "kernel_size: collections.abc.Sequence[int], "
            "stride: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a generative sparse kernel relation."
    );
    module.def(
        "build_submanifold_kernel_relation",
        [](nb::handle coords,
           nb::handle active_rows,
           Triple kernel_size,
           Triple dilation) {
            return relation_tuple(build_submanifold_kernel_relation(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                kernel_size,
                dilation
            ));
        },
        "coords"_a,
        "active_rows"_a,
        "kernel_size"_a,
        "dilation"_a,
        nb::sig(
            "def build_submanifold_kernel_relation(coords: mlx.core.array, "
            "active_rows: mlx.core.array, "
            "kernel_size: collections.abc.Sequence[int], "
            "dilation: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a submanifold sparse kernel relation."
    );
    module.def(
        "build_transposed_kernel_relation",
        [](nb::handle coords,
           nb::handle active_rows,
           Triple kernel_size,
           Triple stride,
           Triple padding,
           Triple dilation) {
            return relation_tuple(build_transposed_kernel_relation(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                kernel_size,
                stride,
                padding,
                dilation
            ));
        },
        "coords"_a,
        "active_rows"_a,
        "kernel_size"_a,
        "stride"_a,
        "padding"_a,
        "dilation"_a,
        nb::sig(
            "def build_transposed_kernel_relation(coords: mlx.core.array, "
            "active_rows: mlx.core.array, "
            "kernel_size: collections.abc.Sequence[int], "
            "stride: collections.abc.Sequence[int], "
            "padding: collections.abc.Sequence[int], "
            "dilation: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a transposed sparse kernel relation."
    );
    module.def(
        "build_target_kernel_relation",
        [](nb::handle coords,
           nb::handle active_rows,
           nb::handle target_coords,
           nb::handle target_active_rows,
           Triple kernel_size,
           Triple stride,
           Triple padding,
           Triple dilation) {
            return relation_tuple(build_target_kernel_relation(
                array_arg(coords, "coords"),
                array_arg(active_rows, "active_rows"),
                array_arg(target_coords, "target_coords"),
                array_arg(target_active_rows, "target_active_rows"),
                kernel_size,
                stride,
                padding,
                dilation
            ));
        },
        "coords"_a,
        "active_rows"_a,
        "target_coords"_a,
        "target_active_rows"_a,
        "kernel_size"_a,
        "stride"_a,
        "padding"_a,
        "dilation"_a,
        nb::sig(
            "def build_target_kernel_relation(coords: mlx.core.array, "
            "active_rows: mlx.core.array, target_coords: mlx.core.array, "
            "target_active_rows: mlx.core.array, "
            "kernel_size: collections.abc.Sequence[int], "
            "stride: collections.abc.Sequence[int], "
            "padding: collections.abc.Sequence[int], "
            "dilation: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a target-coordinate sparse kernel relation."
    );
    module.def(
        "build_relation_implicit_gemm_view",
        [](nb::handle source_coords,
           nb::handle source_active_rows,
           nb::handle output_coords,
           nb::handle output_active_rows,
           nb::handle offsets,
           Triple stride,
           Triple padding) {
            return implicit_gemm_view_tuple(build_relation_implicit_gemm_view(
                array_arg(source_coords, "source_coords"),
                array_arg(source_active_rows, "source_active_rows"),
                array_arg(output_coords, "output_coords"),
                array_arg(output_active_rows, "output_active_rows"),
                array_arg(offsets, "offsets"),
                CoordRelationOp::Forward,
                stride,
                padding
            ));
        },
        "source_coords"_a,
        "source_active_rows"_a,
        "output_coords"_a,
        "output_active_rows"_a,
        "offsets"_a,
        "stride"_a,
        "padding"_a,
        nb::sig(
            "def build_relation_implicit_gemm_view(source_coords: "
            "mlx.core.array, source_active_rows: mlx.core.array, "
            "output_coords: mlx.core.array, output_active_rows: "
            "mlx.core.array, offsets: mlx.core.array, "
            "stride: collections.abc.Sequence[int], "
            "padding: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array]"
        ),
        "Build a direct implicit-GEMM relation view."
    );
    module.def(
        "build_relation_implicit_gemm_view_from_edges",
        [](nb::handle in_rows,
           nb::handle out_rows,
           nb::handle kernel_ids,
           nb::handle counts,
           int output_rows,
           int kernel_count) {
            return implicit_gemm_view_tuple(
                build_relation_implicit_gemm_view_from_edges(
                    array_arg(in_rows, "in_rows"),
                    array_arg(out_rows, "out_rows"),
                    array_arg(kernel_ids, "kernel_ids"),
                    array_arg(counts, "counts"),
                    output_rows,
                    kernel_count
                )
            );
        },
        "in_rows"_a,
        "out_rows"_a,
        "kernel_ids"_a,
        "counts"_a,
        "output_rows"_a,
        "kernel_count"_a,
        nb::sig(
            "def build_relation_implicit_gemm_view_from_edges(in_rows: "
            "mlx.core.array, out_rows: mlx.core.array, kernel_ids: "
            "mlx.core.array, counts: mlx.core.array, output_rows: int, "
            "kernel_count: int) -> tuple[mlx.core.array, mlx.core.array]"
        ),
        "Build an implicit-GEMM relation view by scattering existing edges."
    );
    module.def(
        "build_target_transposed_implicit_gemm_view",
        [](nb::handle source_coords,
           nb::handle source_active_rows,
           nb::handle target_coords,
           nb::handle target_active_rows,
           nb::handle offsets,
           Triple stride,
           Triple padding) {
            return implicit_gemm_view_tuple(build_relation_implicit_gemm_view(
                array_arg(source_coords, "source_coords"),
                array_arg(source_active_rows, "source_active_rows"),
                array_arg(target_coords, "target_coords"),
                array_arg(target_active_rows, "target_active_rows"),
                array_arg(offsets, "offsets"),
                CoordRelationOp::Transposed,
                stride,
                padding
            ));
        },
        "source_coords"_a,
        "source_active_rows"_a,
        "target_coords"_a,
        "target_active_rows"_a,
        "offsets"_a,
        "stride"_a,
        "padding"_a,
        nb::sig(
            "def build_target_transposed_implicit_gemm_view(source_coords: "
            "mlx.core.array, source_active_rows: mlx.core.array, "
            "target_coords: mlx.core.array, target_active_rows: "
            "mlx.core.array, offsets: mlx.core.array, "
            "stride: collections.abc.Sequence[int], "
            "padding: collections.abc.Sequence[int]) -> "
            "tuple[mlx.core.array, mlx.core.array]"
        ),
        "Build an explicit-target transposed implicit-GEMM relation view."
    );
    module.def(
        "build_knn_relation",
        [](nb::handle source_coords,
           nb::handle source_active_rows,
           nb::handle query_coords,
           nb::handle query_active_rows,
           int k) {
            return neighbor_tuple(build_knn_relation(
                array_arg(source_coords, "source_coords"),
                array_arg(source_active_rows, "source_active_rows"),
                array_arg(query_coords, "query_coords"),
                array_arg(query_active_rows, "query_active_rows"),
                k
            ));
        },
        "source_coords"_a,
        "source_active_rows"_a,
        "query_coords"_a,
        "query_active_rows"_a,
        "k"_a,
        nb::sig(
            "def build_knn_relation(source_coords: mlx.core.array, "
            "source_active_rows: mlx.core.array, "
            "query_coords: mlx.core.array, "
            "query_active_rows: mlx.core.array, k: int) -> "
            "tuple[mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array]"
        ),
        "Build a semantic KNN neighbor relation."
    );
    module.def(
        "build_radius_relation",
        [](nb::handle source_coords,
           nb::handle source_active_rows,
           nb::handle query_coords,
           nb::handle query_active_rows,
           double radius,
           int max_neighbors) {
            return neighbor_tuple(build_radius_relation(
                array_arg(source_coords, "source_coords"),
                array_arg(source_active_rows, "source_active_rows"),
                array_arg(query_coords, "query_coords"),
                array_arg(query_active_rows, "query_active_rows"),
                radius,
                max_neighbors
            ));
        },
        "source_coords"_a,
        "source_active_rows"_a,
        "query_coords"_a,
        "query_active_rows"_a,
        "radius"_a,
        "max_neighbors"_a,
        nb::sig(
            "def build_radius_relation(source_coords: mlx.core.array, "
            "source_active_rows: mlx.core.array, "
            "query_coords: mlx.core.array, "
            "query_active_rows: mlx.core.array, radius: float, "
            "max_neighbors: int) -> tuple[mlx.core.array, mlx.core.array, "
            "mlx.core.array, mlx.core.array, mlx.core.array, "
            "mlx.core.array]"
        ),
        "Build a semantic radius-query neighbor relation."
    );
}

} // namespace mlx_lattice::bindings
