Convolution routes
==================

Sparse convolution has the richest backend selection matrix in the project. The
public operations are:

* :func:`mlx_lattice.ops.conv3d`;
* :func:`mlx_lattice.ops.subm_conv3d`;
* :func:`mlx_lattice.ops.conv_transpose3d`;
* :func:`mlx_lattice.ops.generative_conv_transpose3d`;
* :func:`mlx_lattice.ops.normalized_subm_conv3d`;
* :func:`mlx_lattice.ops.normalized_conv_transpose3d`;
* :func:`mlx_lattice.ops.normalized_generative_conv_transpose3d`.

All four routes reduce over relation edges. The difference is how the output
coordinate support is produced.

Semantic map kinds
------------------

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - Map kind
     - Builder
     - Output support
   * - ``forward``
     - ``CoordinateManager.kernel_relation``
     - Produced from input coordinates, stride, padding, and dilation.
   * - ``target``
     - ``CoordinateManager.target_kernel_relation``
     - Explicit target coordinates supplied to ``conv3d``.
   * - ``submanifold``
     - ``CoordinateManager.submanifold_kernel_relation``
     - Output support is the input coordinate identity; no coordinate
       expansion is performed.
   * - ``transposed``
     - ``CoordinateManager.transposed_kernel_relation``
     - Expanded support for transpose convolution.
   * - ``target transposed``
     - ``CoordinateManager.target_transposed_view``
     - Caller-owned fine support using the indexed transpose equation.
   * - ``generative``
     - ``CoordinateManager.generative_relation``
     - Generated support from a transpose-convolution rule.

Kernel relations for ``forward``, ``target``, ``submanifold``, ``transposed``,
and ``generative`` are eligible for the sorted implicit-GEMM forward route.
Caller-owned target-transpose views use the same eligible TensorOps route and
fall back to the generic gather when the shape predicate fails.

Weight-normalized routes
------------------------

The normalized convolution family preserves the same relation and output
support as its unnormalized counterpart. For non-pointwise kernels it computes

.. math::

   Y = \frac{\operatorname{conv}(X, W)}
            {\sqrt{\operatorname{conv}(\mathbf{1}, W^2) + \varepsilon}} + b.

The numerator and denominator passes reuse the coordinate manager's cached
relation. The denominator remains weight-dependent, which preserves the exact
training derivative expected by exported models. A ``1x1x1`` kernel bypasses
normalization and uses the ordinary pointwise projection. Packed weights are
not accepted because their squared-weight normalization would not preserve the
declared quantized contract.

Transpose modules accept an optional second positional target. Without it they
generate or recover support according to their module family. With it, ordinary
and generative modules both evaluate on that exact support using
``target = source * stride + offset * dilation - padding``. The target relation
is cached by source key, target key, and kernel geometry.

Floating forward routes
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Route
     - Predicate
     - Notes
   * - Pointwise matmul
     - ``1x1x1`` kernel, stride 1, no padding/dilation, no explicit target
       support
     - Preserves coordinates. Metal FP32 uses a native projection checked
       against the shared binary64 oracle; other dtypes use matrix
       multiplication.
   * - Generic relation traversal
     - Any valid relation convolution not captured by a more specific route
     - Consumes edge arrays plus output/input/kernel CSR views.
   * - Dense-channel Metal kernels
     - 5D dense weight layout, ``C_in`` and ``C_out`` in ``{16, 32, 64}``,
       ``K >= 16``, output capacity at least ``4096``
     - Specialized forward kernels for common channel-aligned 3D convolutions.
   * - ``cout16`` Metal kernels
     - ``C_out == 16`` and either ``K >= 16`` with output capacity at least
       ``4096`` or output capacity at least ``50000``
     - Optimizes the small-output-channel case.
   * - ``vec4`` Metal kernel
     - fp32 features and ``C_out`` divisible by 4
     - Vectorized output-channel traversal.
   * - fp16 gather kernel
     - fp16 features
     - Uses gather-style traversal instead of fp32 atomic fallback.
   * - fp32 atomic kernel
     - fp32 features when no gather/vector route is selected
     - Accumulates by relation edge.

Sorted floating-point implicit-GEMM
-----------------------------------

The Python predicate for the sorted floating route is:

.. math::

   \operatorname{kind} \in
   \{\text{forward}, \text{target}, \text{submanifold},
   \text{transposed}, \text{generative}\},
   \quad X,W \in \{\mathrm{fp16},\mathrm{fp32}\},
   \quad \operatorname{dtype}(X)=\operatorname{dtype}(W),
   \quad K\leq 32,
   \quad C_{in},C_{out}\in\{16,32,64,128\}.

For a 5D dense weight, the Python layer maps
``(C_out, Kx, Ky, Kz, C_in)`` into a contiguous ``(K, C_in, C_out)`` tensor
before dispatch. Input and output channel counts need not match.

The Metal runtime then chooses between:

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Route
     - Additional predicate
     - Kernel family
   * - TensorOps sorted contraction
     - Neural-accelerator capability, contiguous matching fp16 or fp32
       features/weights, sorted relation view
     - Row-stationary TensorOps kernels with 32- or 64-row tiles, compiled for
       every pair of ``C_in`` and ``C_out`` in the predicate.
   * - Direct sorted reference route
     - Same shape/layout predicate but TensorOps is not preferred
     - General direct Metal kernel.

FP16 TensorOps kernels use FP32 accumulation when either channel edge is 16,
and use the faster FP16 accumulation tile for the C32/C64/C128 family. FP32
TensorOps kernels use FP32 accumulation throughout. Execution stores the
declared feature dtype.

The sorted view stores:

.. math::

   \texttt{sorted\_out\_in\_map} \in \mathbb{Z}^{N_{out}\times K},
   \qquad
   \texttt{sorted\_kv\_out\_in\_map} \in \mathbb{Z}^{K\times N_{out}}.

``reorder_rows`` maps sorted output rows back to public output order, and
``tile_masks`` stores occupancy masks for 64-row tiles.

Quantized forward routes
------------------------

Packed quantized convolution is selected by passing ``QuantizedWeight``.
Supported bit widths are 4 and 8. Packed weights use ``uint32`` storage, affine
scales, affine biases, and group size ``32``, ``64``, or ``128``.

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Route
     - Predicate
     - Notes
   * - Direct packed convolution
     - Any valid quantized relation convolution
     - Metal kernels dispatch by feature dtype and bit width:
       fp16/fp32 × int4/int8.
   * - Sorted quantized implicit-GEMM
     - Sorted plan present, fp16 features, ``K<=32``, storage channels and
       ``C_out`` in ``{16,32,64,128}``, group size no larger than storage
       channels, TensorOps tier not unavailable
     - Contracts in sorted order and reorders output rows.
   * - TensorOps quantized contraction
     - fp16 features, ``K<=32``, storage channels and ``C_out`` in
       ``{16,32,64,128}``, ``group_size == storage channels``, neural
       acceleration
     - Dequantizes a temporary fp16 weight tile and runs TensorOps contraction.

When logical ``C_in`` is smaller than packed storage, the Python layer pads
features with zeros to the storage width before TensorOps execution. The zero
padding leaves the logical contraction unchanged.

The direct packed route computes the affine reconstruction per group:

.. math::

   w_{q} = s_g\,q + b_g,
   \qquad
   y = \sum_g \sum_{c \in g} x_c\,w_{q,c}.

Autodiff routes
---------------

Floating sparse convolution defines JVP and VJP for features and weights.
Backward execution has its own Metal route selection:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Backward path
     - Predicate
     - Route
   * - Input gradient TensorOps
     - ``C_in = C_out = 16``, ``K >= 16``, mapped weight layout, input capacity
       at least ``32768``, neural acceleration, fp32 path
     - TensorOps input-gradient contraction.
   * - Input gradient dense-channel kernels
     - Dense 5D weight, input capacity at least ``4096``, supported channel
       pairs
     - Specialized dense-channel kernels; grouped dense route is selected at
       larger input capacities.
   * - Weight gradient TensorOps
     - ``C_in`` and ``C_out`` in ``{16,32,64,128}``, ``K >= 16``, input capacity at
       least ``32768``, neural acceleration
     - Partitioned TensorOps contraction followed by reduction.
   * - Weight gradient classic kernels
     - fp16, block4-compatible channels, ``C_out=16`` cases, dense square
       channel cases, or generic fallback
     - Classic Metal kernels selected by channel, kernel volume, edge count,
       and input capacity.

Quantized convolution is inference-oriented in the public surface. If a
training path requires gradients through packed weights, dequantize explicitly
and use the floating route.

Weight layouts
--------------

Floating convolution accepts:

* dense 5D layout ``(C_out, Kx, Ky, Kz, C_in)``;
* mapped kernel-major layout ``(K, C_in, C_out)`` for internal sorted routes.

The sorted floating route requires mapped ``(27, C, C)`` storage. The public
``conv3d`` call can still receive 5D dense weights; Python maps and caches the
contiguous internal view.

Validation checklist
--------------------

When diagnosing a convolution route, record:

* map kind: forward, target, submanifold, transposed, or generative;
* feature dtype and coordinate dtype;
* dense versus quantized weight;
* kernel volume ``K``;
* ``C_in`` and ``C_out``;
* relation output capacity and edge count;
* Metal capability tier when running on GPU.

Related API and references
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Need
     - Page
     - Notes
   * - Functional convolution signatures
     - :doc:`../../api/ops/conv`
     - ``conv3d``, ``subm_conv3d``, transpose, and generative transpose.
   * - Module wrappers
     - :doc:`../../api/nn/convolution`
     - ``Conv3d``/``SubmConv3d`` and quantized module variants.
   * - Relation model
     - :doc:`../concepts/coordinates-relations`
     - Edge arrays, CSR views, implicit-GEMM maps, and sorted views.
   * - Sparse tensor metadata
     - :doc:`../concepts/sparse-tensor`
     - Coordinate identity and stride updates for output tensors.
   * - Packed weights
     - :doc:`../../api/core/quantized-weights`
     - ``QuantizedWeight`` layout and dequantized validation contract.
