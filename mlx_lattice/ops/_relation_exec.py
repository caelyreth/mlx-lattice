from __future__ import annotations

import weakref
from typing import cast

import mlx.core as mx

from mlx_lattice._native import ext
from mlx_lattice.core.quantized import QuantizedWeight
from mlx_lattice.core.relations import (
    KernelRelation,
    RelationImplicitGemmView,
)

_PACKED_WEIGHT_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[mx.array], tuple[int, ...], mx.Dtype, mx.array
    ],
] = {}

_PADDED_COUT16_WEIGHT_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[mx.array], tuple[int, ...], mx.Dtype, mx.array
    ],
] = {}

# Small relations do not amortize a specialized denominator dispatch.
_NORMALIZATION_CSR_MIN_ROWS = 1 << 16


def sparse_quantized_conv_features_from_relation(
    feats: mx.array,
    weight: QuantizedWeight,
    relation: KernelRelation,
) -> mx.array:
    """Execute quantized sparse convolution over a prebuilt relation."""
    if feats.dtype not in (mx.float16, mx.float32):
        raise ValueError('features must be float16 or float32.')
    output_dtype = feats.dtype
    feats = feats.astype(weight.scales.dtype)
    if relation.n_out_capacity is None or relation.n_kernels is None:
        raise ValueError(
            'kernel relation is missing static shape metadata.'
        )
    if relation.n_kernels != weight.weight.shape[0]:
        raise ValueError(
            'quantized weight kernel rows must match the relation.'
        )
    sorted_kv_out_in_map = _empty_i32()
    reorder_rows = _empty_i32()
    tile_masks = _empty_i32()
    use_sorted = _can_use_sorted_quantized_implicit_gemm(
        feats, weight, relation
    )
    contract_in_channels = weight.in_channels
    if use_sorted:
        if int(feats.shape[1]) != weight.storage_in_channels:
            feats = mx.pad(
                feats,
                [
                    (0, 0),
                    (0, weight.storage_in_channels - int(feats.shape[1])),
                ],
            )
        contract_in_channels = weight.storage_in_channels
        view = relation.require_sorted_implicit_gemm()
        sorted_kv_out_in_map = view.sorted_kv_out_in_map
        reorder_rows = view.reorder_rows
        tile_masks = view.tile_masks
    out = ext.sparse_quantized_conv_features(
        feats,
        weight.weight,
        weight.scales,
        weight.biases,
        relation.edges.in_rows,
        relation.edges.out_rows,
        relation.edges.kernel_ids,
        relation.counts,
        relation.output_csr.row_offsets,
        sorted_kv_out_in_map,
        reorder_rows,
        tile_masks,
        relation.n_out_capacity,
        relation.n_kernels,
        contract_in_channels,
        weight.out_channels,
        weight.storage_in_channels,
        weight.group_size,
        weight.bits,
    )
    return out.astype(output_dtype)


def _empty_i32() -> mx.array:
    return mx.array([], dtype=mx.int32)


def _can_use_sorted_quantized_implicit_gemm(
    feats: mx.array,
    weight: QuantizedWeight,
    relation: KernelRelation,
) -> bool:
    channels = (16, 32, 64, 128)
    return (
        mx.default_device().type == mx.gpu
        and relation.contract.kind
        in ('forward', 'target', 'submanifold', 'transposed', 'generative')
        and feats.dtype == mx.float16
        and feats.ndim == 2
        and relation.n_kernels is not None
        and 1 <= relation.n_kernels <= 32
        and weight.storage_in_channels >= weight.in_channels
        and weight.storage_in_channels in channels
        and weight.out_channels in channels
        and weight.group_size <= weight.storage_in_channels
        and int(feats.shape[1]) == weight.in_channels
    )


def sparse_conv_features_from_relation(
    feats: mx.array,
    weight: mx.array,
    relation: KernelRelation,
) -> mx.array:
    """Execute sparse convolution over a prebuilt relation."""
    if relation.n_out_capacity is None or relation.n_kernels is None:
        raise ValueError(
            'kernel relation is missing static shape metadata.'
        )
    if _can_pad_cout14_to_cout16(feats, weight, relation):
        return sparse_conv_features_from_relation(
            feats, _pad_cout14_weight_to_cout16(weight), relation
        )[:, :14]
    if _can_use_sorted_implicit_gemm(feats, weight, relation):
        return sparse_conv_features_sorted_from_relation(
            feats, weight, relation
        )
    input_csr = relation.input_csr
    kernel_csr = relation.kernel_csr
    if input_csr.edge_ids is None or kernel_csr.edge_ids is None:
        raise ValueError('kernel relation is missing grouped CSR views.')
    return ext.sparse_conv_features(
        feats,
        weight,
        relation.edges.in_rows,
        relation.edges.out_rows,
        relation.edges.kernel_ids,
        relation.counts,
        relation.output_csr.row_offsets,
        input_csr.row_offsets,
        input_csr.edge_ids,
        kernel_csr.row_offsets,
        kernel_csr.edge_ids,
        relation.n_out_capacity,
        relation.n_kernels,
    )


def _can_pad_cout14_to_cout16(
    feats: mx.array,
    weight: mx.array,
    relation: KernelRelation,
) -> bool:
    """Use the C16 dense kernel for large C64-to-C14 output heads."""
    if (
        relation.contract.kind != 'submanifold'
        or relation.n_kernels != 27
        or relation.n_out_capacity is None
        or relation.n_out_capacity < 4096
        or feats.dtype != mx.float16
        or feats.ndim != 2
        or int(feats.shape[1]) != 64
        or weight.dtype != mx.float16
    ):
        return False
    if weight.ndim == 3:
        return tuple(int(dim) for dim in weight.shape) == (27, 64, 14)
    return weight.ndim == 5 and tuple(int(dim) for dim in weight.shape) == (
        14,
        3,
        3,
        3,
        64,
    )


def _pad_cout14_weight_to_cout16(weight: mx.array) -> mx.array:
    cache_key = id(weight)
    shape = tuple(int(dim) for dim in weight.shape)
    cached = _PADDED_COUT16_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        cached_ref, cached_shape, cached_dtype, cached_weight = cached
        if (
            cached_ref() is weight
            and cached_shape == shape
            and cached_dtype == weight.dtype
        ):
            return cached_weight

    pad_width = (
        [(0, 0), (0, 0), (0, 2)]
        if weight.ndim == 3
        else [
            (0, 2),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
        ]
    )
    padded = mx.pad(weight, pad_width)

    def clear_cached_weight(
        ref: weakref.ReferenceType[mx.array], key: int = cache_key
    ) -> None:
        cached_entry = _PADDED_COUT16_WEIGHT_CACHE.get(key)
        if cached_entry is not None and cached_entry[0] is ref:
            _PADDED_COUT16_WEIGHT_CACHE.pop(key, None)

    _PADDED_COUT16_WEIGHT_CACHE[cache_key] = (
        weakref.ref(weight, clear_cached_weight),
        shape,
        weight.dtype,
        padded,
    )
    return padded


def sparse_conv_features_sorted_from_relation(
    feats: mx.array,
    weight: mx.array,
    relation: KernelRelation,
    *,
    store_sorted: bool = False,
) -> mx.array:
    """Execute the sorted implicit-GEMM convolution path explicitly."""
    if relation.n_out_capacity is None or relation.n_kernels is None:
        raise ValueError(
            'kernel relation is missing static shape metadata.'
        )
    if not _can_use_sorted_implicit_gemm(feats, weight, relation):
        raise ValueError(
            'sorted implicit GEMM is not supported for this relation, '
            'feature tensor, or weight tensor.'
        )
    view = relation.require_sorted_implicit_gemm()
    return ext.sparse_conv_features_sorted_implicit_gemm(
        feats,
        mapped_conv_weight(weight),
        view.sorted_out_in_map,
        view.sorted_kv_out_in_map,
        view.reorder_rows,
        view.tile_masks,
        relation.edges.in_rows,
        relation.edges.out_rows,
        relation.edges.kernel_ids,
        relation.counts,
        relation.output_csr.row_offsets,
        relation.input_csr.row_offsets,
        relation.in_edge_ids,
        relation.kernel_csr.row_offsets,
        relation.kernel_edge_ids,
        relation.n_out_capacity,
        relation.n_kernels,
        store_sorted=store_sorted,
    )


def _can_use_sorted_view(
    feats: mx.array,
    weight: mx.array,
    view: RelationImplicitGemmView,
) -> bool:
    channels = (16, 32, 64, 128)
    kernel_count = int(view.out_in_map.shape[1])
    if mx.default_device().type != mx.gpu:
        return False
    if feats.dtype not in (mx.float16, mx.float32):
        return False
    if weight.dtype != feats.dtype:
        return False
    if feats.ndim != 2 or int(feats.shape[1]) not in channels:
        return False
    if not 1 <= kernel_count <= 32 or weight.ndim not in (3, 5):
        return False
    in_channels = int(feats.shape[1])
    if weight.ndim == 3:
        return (
            int(weight.shape[0]) == kernel_count
            and int(weight.shape[1]) == in_channels
            and int(weight.shape[2]) in channels
        )
    return (
        int(weight.shape[0]) in channels
        and int(weight.shape[1])
        * int(weight.shape[2])
        * int(weight.shape[3])
        == kernel_count
        and int(weight.shape[4]) == in_channels
    )


def sparse_conv_features_sorted_from_view(
    feats: mx.array,
    weight: mx.array,
    view: RelationImplicitGemmView,
) -> mx.array:
    """Run an explicit relation view through sorted TensorOps execution."""
    if not _can_use_sorted_view(feats, weight, view):
        raise ValueError(
            'sorted implicit GEMM is not supported for this relation view.'
        )
    sorted_view = view.sorted()
    rows, kernel_count = (int(value) for value in view.out_in_map.shape)
    empty = mx.array([], dtype=mx.int32)
    counts = mx.array([0, rows], dtype=mx.int32)
    row_offsets = mx.zeros((rows + 1,), dtype=mx.int32)

    @mx.custom_function
    def run(feature_values, weight_values):
        return ext.sparse_conv_features_sorted_implicit_gemm(
            feature_values,
            mapped_conv_weight(weight_values),
            sorted_view.sorted_out_in_map,
            sorted_view.sorted_kv_out_in_map,
            sorted_view.reorder_rows,
            sorted_view.tile_masks,
            empty,
            empty,
            empty,
            counts,
            row_offsets,
            empty,
            empty,
            empty,
            empty,
            rows,
            kernel_count,
            False,
        )

    @run.vjp
    def run_vjp(primals, cotangent, output):
        del output
        feature_values, weight_values = primals

        def generic(features, weights):
            return sparse_conv_features_from_implicit_gemm_view(
                features, weights, view.out_in_map
            )

        _, gradients = mx.vjp(
            generic,
            [feature_values, weight_values],
            [cotangent],
        )
        return gradients

    @run.jvp
    def run_jvp(primals, tangents):
        def generic(features, weights):
            return sparse_conv_features_from_implicit_gemm_view(
                features, weights, view.out_in_map
            )

        _, tangent_outputs = mx.jvp(
            generic,
            list(primals),
            list(tangents),
        )
        return tangent_outputs[0]

    # The native primitive receives a mapped weight, while autodiff receives
    # the public weight layout and evaluates through the generic gather.
    return cast(mx.array, run(feats, weight))


def sparse_conv_normalization_denominator_from_relation(
    unit_feats: mx.array,
    squared_weight: mx.array,
    relation: KernelRelation,
) -> mx.array | None:
    """Reduce FP16 denominators in canonical output-CSR edge order."""
    if relation.contract.kind != 'submanifold':
        return None
    if unit_feats.dtype != mx.float16 or squared_weight.dtype != mx.float16:
        return None
    if (
        relation.n_kernels != 27
        or unit_feats.ndim != 2
        or int(unit_feats.shape[0]) < _NORMALIZATION_CSR_MIN_ROWS
    ):
        return None

    mapped_weight = mapped_conv_weight(squared_weight)
    if (
        mapped_weight.ndim != 3
        or int(mapped_weight.shape[0]) != 27
        or int(mapped_weight.shape[1]) % 4 != 0
        or int(mapped_weight.shape[1]) != int(unit_feats.shape[1])
    ):
        return None
    # Square C32/C64 convolutions use a different TensorOps accumulation
    # contract. Keep their denominator on the numerator's existing kernel.
    if _can_use_sorted_implicit_gemm(unit_feats, squared_weight, relation):
        return None

    @mx.custom_function
    def csr_denominator(
        feats_arg: mx.array,
        weight_arg: mx.array,
    ) -> mx.array:
        del feats_arg
        return ext.sparse_conv_normalization_denominator(
            mapped_conv_weight(weight_arg),
            relation.edges.kernel_ids,
            relation.counts,
            relation.output_csr.row_offsets,
        )

    @csr_denominator.vjp
    def denominator_vjp(primals, cotangent, output):
        del output

        def full_denominator(feats_arg, weight_arg):
            return sparse_conv_features_from_relation(
                feats_arg, weight_arg, relation
            )

        _, gradients = mx.vjp(
            full_denominator,
            list(primals),
            [cotangent],
        )
        return tuple(gradients)

    @csr_denominator.jvp
    def denominator_jvp(primals, tangents):
        def full_denominator(feats_arg, weight_arg):
            return sparse_conv_features_from_relation(
                feats_arg, weight_arg, relation
            )

        _, tangent = mx.jvp(
            full_denominator,
            list(primals),
            list(tangents),
        )
        return tangent[0]

    return cast(mx.array, csr_denominator(unit_feats, squared_weight))


def sparse_conv_features_sorted_direct_reference_from_relation(
    feats: mx.array,
    weight: mx.array,
    relation: KernelRelation,
    *,
    store_sorted: bool = False,
) -> mx.array:
    """Execute the sorted direct reference path for diagnostics/tests."""
    if relation.n_out_capacity is None or relation.n_kernels is None:
        raise ValueError(
            'kernel relation is missing static shape metadata.'
        )
    if not _can_use_sorted_implicit_gemm(feats, weight, relation):
        raise ValueError(
            'sorted direct convolution reference is not supported for this '
            'relation, feature tensor, or weight tensor.'
        )
    view = relation.require_sorted_implicit_gemm()
    return ext.sparse_conv_features_sorted_direct_reference(
        feats,
        mapped_conv_weight(weight),
        view.sorted_out_in_map,
        view.reorder_rows,
        view.tile_masks,
        relation.n_out_capacity,
        relation.n_kernels,
        store_sorted=store_sorted,
    )


def _can_use_sorted_implicit_gemm(
    feats: mx.array,
    weight: mx.array,
    relation: KernelRelation,
) -> bool:
    if mx.default_device().type != mx.gpu:
        return False
    if relation.contract.kind not in (
        'forward',
        'target',
        'submanifold',
        'transposed',
        'generative',
    ):
        return False
    if feats.dtype not in (mx.float16, mx.float32):
        return False
    if weight.dtype != feats.dtype:
        return False
    if relation.n_kernels is None or not 1 <= relation.n_kernels <= 32:
        return False
    channels = (16, 32, 64, 128)
    if feats.ndim != 2 or int(feats.shape[1]) not in channels:
        return False
    in_channels = int(feats.shape[1])
    if weight.ndim == 3:
        return (
            int(weight.shape[0]) == relation.n_kernels
            and int(weight.shape[1]) == in_channels
            and int(weight.shape[2]) in channels
        )
    return (
        weight.ndim == 5
        and int(weight.shape[0]) in channels
        and int(weight.shape[1])
        * int(weight.shape[2])
        * int(weight.shape[3])
        == relation.n_kernels
        and int(weight.shape[4]) == in_channels
    )


def mapped_conv_weight(weight: mx.array) -> mx.array:
    if weight.ndim == 3:
        return weight
    cache_key = id(weight)
    shape = tuple(int(dim) for dim in weight.shape)
    cached = _PACKED_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        cached_ref, cached_shape, cached_dtype, cached_weight = cached
        if (
            cached_ref() is weight
            and cached_shape == shape
            and cached_dtype == weight.dtype
        ):
            return cached_weight
    out_channels = int(weight.shape[0])
    in_channels = int(weight.shape[4])
    packed = mx.contiguous(
        weight.transpose(1, 2, 3, 4, 0).reshape(
            (-1, in_channels, out_channels)
        )
    )

    def clear_cached_weight(
        ref: weakref.ReferenceType[mx.array], key: int = cache_key
    ) -> None:
        cached_entry = _PACKED_WEIGHT_CACHE.get(key)
        if cached_entry is not None and cached_entry[0] is ref:
            _PACKED_WEIGHT_CACHE.pop(key, None)

    weight_ref = weakref.ref(weight, clear_cached_weight)
    _PACKED_WEIGHT_CACHE[cache_key] = (
        weight_ref,
        shape,
        weight.dtype,
        packed,
    )
    return packed


def sparse_conv_features_from_implicit_gemm_view(
    feats: mx.array,
    weight: mx.array,
    out_in_map: mx.array,
) -> mx.array:
    """Execute dense convolution from an output-row by kernel-offset map."""
    mapped = mapped_conv_weight(weight)
    if mapped.ndim == 2:
        mapped = mapped[None, ...]
    if int(mapped.shape[0]) != int(out_in_map.shape[1]):
        raise ValueError(
            'weight kernel rows must match out_in_map columns.'
        )
    valid = out_in_map >= 0
    gathered = mx.take(feats, mx.maximum(out_in_map, 0), axis=0)
    gathered = gathered * valid[..., None].astype(feats.dtype)
    return mx.einsum('nki,kio->no', gathered, mapped)


def sparse_pool_features_from_relation(
    feats: mx.array,
    relation: KernelRelation,
    *,
    input_exclusive: bool,
    mode: str,
) -> mx.array:
    """Execute sparse pooling over a prebuilt kernel relation."""
    if relation.n_out_capacity is None or relation.n_kernels is None:
        raise ValueError(
            'kernel relation is missing static shape metadata.'
        )
    return ext.sparse_pool_features(
        feats,
        relation.edges.in_rows,
        relation.edges.out_rows,
        relation.edges.kernel_ids,
        relation.output_csr.row_offsets,
        relation.counts,
        input_exclusive,
        mode,
        relation.n_out_capacity,
        relation.n_kernels,
    )
