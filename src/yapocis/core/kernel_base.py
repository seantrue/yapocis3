#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""
Base class for backend kernel wrappers.

This module provides KernelBase, a shared implementation of common kernel
operations across all GPU backends (OpenCL, Metal, CUDA). The methods in this
class are 100% identical across backends and handle:

- Device memory operations (read/write/ensure)
- Parameter mapping (map_arguments)
- Buffer allocation (handle_in/out/inout/outlike/resident)
- Dimension extraction (widthof/heightof/sizeof with backend-specific packaging)
- Return value preparation (prepare_return)

Backend-specific classes inherit from this base and implement:
- Kernel execution (backend-specific API calls)
- Scalar packaging (_package_dimension) - raw scalar vs 1-element array
- Synchronization (event/stream handling)
"""

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from yapocis.core.interface import as_vectors, from_vectors
from yapocis.utils.stereo_typing import Array


class KernelBase(ABC):
    """
    Base class for GPU kernel wrappers providing common functionality.

    This class extracts the 100% identical methods that exist across all GPU
    backends (OpenCL, Metal, CUDA) to eliminate code duplication and provide
    a single source of truth for shared kernel logic.

    Backend-specific subclasses must implement:
    - __init__() with backend-specific initialization
    - __call__() with backend-specific kernel execution
    - Dimension handlers (handle_widthof, handle_heightof, etc.)
      with appropriate scalar packaging for their API
    """

    # The current call's Python arguments, for the size hooks. Cleared when the
    # call returns or raises, so a kernel never keeps its arguments alive (#100).
    _current_args: tuple | None = None

    def read(self, a: Array):
        """Read array data from GPU buffer to NumPy array."""
        return self.kernel_manager.dmgr.read(a)

    def write(self, a: Array, wait=True):
        """Write array data from NumPy array to GPU buffer."""
        return self.kernel_manager.dmgr.write(a, wait=wait)

    def ensure(self, a: Array):
        """Ensure array exists as GPU buffer (allocate if needed)."""
        return self.kernel_manager.dmgr.ensure(a)

    def map_arguments(self):
        """
        Build parameter position maps for kernel arguments.

        Creates:
        - self.argspecs: List of all parameter specs (including derived)
        - self.posbyname: Dict mapping parameter names to positions (excluding derived)
        """
        argspecs = [None] * len(self.params)
        posbyname = {}
        iarg = 0
        for iparam, param in enumerate(self.params):
            argspecs[iparam] = param
            if not param.derived:
                posbyname[param.name] = iarg
                iarg += 1
        self.argspecs = argspecs
        self.posbyname = posbyname

    def _as_vectors(self, args, resident_arrays=None):
        """The call's arguments with each float2/float4 array as an array of vectors (B24)."""
        vectors = [p for p in self.params if not p.derived and p.lanes > 1 and p.hint]
        if not vectors:
            return args
        if resident_arrays:
            raise ValueError(
                f"{self.name}: resident arrays are not supported with float2/float4 parameters"
            )
        args = list(args)
        for p in vectors:
            i = self.posbyname[p.name]
            args[i] = as_vectors(args[i], p.lanes, p.name)
        return tuple(args)

    def handle_in(self, arg, dtype):
        """
        Handle input parameter: convert to dtype and write to GPU.

        Args:
            arg: NumPy array input
            dtype: Target data type

        Returns:
            GPU buffer handle
        """
        arg = arg.astype(dtype, copy=False)
        buf = self.write(arg, wait=not self.async_write)
        return buf

    def handle_inout(self, arg, dtype):
        """
        Handle input/output parameter: write to GPU and track for return.

        Args:
            arg: NumPy array for input/output
            dtype: Target data type

        Returns:
            GPU buffer handle
        """
        arg = arg.astype(dtype, copy=False)
        buf = self.write(arg, wait=not self.async_write)
        self.returns.append((arg, buf))
        return buf

    def handle_out(self, arg, dtype):
        """
        Handle output parameter: ensure GPU buffer exists and track for return.

        Args:
            arg: NumPy array for output
            dtype: Target data type

        Returns:
            GPU buffer handle
        """
        arg = arg.astype(dtype, copy=False)
        buf = self.ensure(arg)
        self.returns.append((arg, buf))
        return buf

    def handle_resident(self, arg, dtype):
        """
        Handle resident parameter: use existing GPU buffer without transfer.

        Resident buffers are already on the GPU and don't need to be written.
        This avoids redundant data transfers for arrays that persist across calls.

        Args:
            arg: NumPy array with existing GPU buffer
            dtype: Target data type

        Returns:
            GPU buffer handle
        """
        arg = arg.astype(dtype, copy=False)
        buf = self.ensure(arg)
        return buf

    def prepare_return(self) -> Any | tuple[Any] | None:
        """
        Read GPU output buffers back to NumPy arrays and prepare return value.

        Returns:
            - None if no outputs
            - Single array if one output
            - Tuple of arrays if multiple outputs
        """
        rvals = []
        for arg, buf in self.returns:
            self.read(arg)
            rvals.append(from_vectors(arg))
        self.returns = []
        if len(rvals) == 0:
            return None
        elif len(rvals) == 1:
            return rvals[0]
        return tuple(rvals)

    @abstractmethod
    def _package_dimension(self, value, dtype):
        """
        Package a dimension value for the backend's kernel API.

        Different backends require different scalar packaging:
        - OpenCL/CUDA: Raw scalar (e.g., np.int32(1024))
        - Metal: 1-element array (e.g., np.array([1024], dtype=np.int32))

        Args:
            value: Integer dimension value
            dtype: NumPy dtype for the value

        Returns:
            Backend-appropriate scalar or array
        """
        pass

    def handle_sizeof(self, arg, dtype):
        """
        Extract total array size (number of elements).

        Args:
            arg: NumPy array
            dtype: Target dtype (default: np.int32)

        Returns:
            Packaged size value
        """
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.size, dtype)

    handle_size_of = handle_sizeof

    def handle_lengthof(self, arg, dtype):
        """
        Extract array length (len() - typically shape[0] for multi-dimensional).

        Args:
            arg: NumPy array
            dtype: Target dtype (default: np.int32)

        Returns:
            Packaged length value
        """
        if not dtype:
            dtype = np.int32
        return self._package_dimension(len(arg), dtype)

    handle_length_of = handle_lengthof

    def handle_widthof(self, arg, dtype):
        """
        Extract array width (shape[0]).

        Args:
            arg: NumPy array
            dtype: Target dtype (default: np.int32)

        Returns:
            Packaged width value
        """
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[0], dtype)

    handle_width_of = handle_widthof

    def handle_heightof(self, arg, dtype):
        """
        Extract array height (shape[1]).

        Args:
            arg: NumPy array
            dtype: Target dtype (default: np.int32)

        Returns:
            Packaged height value
        """
        if not dtype:
            dtype = np.int32
        height = arg.shape[1] if arg.ndim > 1 else 1
        return self._package_dimension(height, dtype)

    handle_height_of = handle_heightof

    def handle_depthof(self, arg, dtype):
        """
        Extract array depth (shape[2]).

        Args:
            arg: NumPy array
            dtype: Target dtype (default: np.int32)

        Returns:
            Packaged depth value
        """
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[2], dtype)

    handle_depth_of = handle_depthof

    # Explicit dimension specifiers: dim_0_of through dim_9_of
    # These directly access shape[N] without ambiguity
    def handle_dim_0_of(self, arg, dtype):
        """Extract dimension 0 (shape[0])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[0], dtype)

    def handle_dim_1_of(self, arg, dtype):
        """Extract dimension 1 (shape[1])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[1], dtype)

    def handle_dim_2_of(self, arg, dtype):
        """Extract dimension 2 (shape[2])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[2], dtype)

    def handle_dim_3_of(self, arg, dtype):
        """Extract dimension 3 (shape[3])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[3], dtype)

    def handle_dim_4_of(self, arg, dtype):
        """Extract dimension 4 (shape[4])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[4], dtype)

    def handle_dim_5_of(self, arg, dtype):
        """Extract dimension 5 (shape[5])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[5], dtype)

    def handle_dim_6_of(self, arg, dtype):
        """Extract dimension 6 (shape[6])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[6], dtype)

    def handle_dim_7_of(self, arg, dtype):
        """Extract dimension 7 (shape[7])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[7], dtype)

    def handle_dim_8_of(self, arg, dtype):
        """Extract dimension 8 (shape[8])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[8], dtype)

    def handle_dim_9_of(self, arg, dtype):
        """Extract dimension 9 (shape[9])."""
        if not dtype:
            dtype = np.int32
        return self._package_dimension(arg.shape[9], dtype)

    def __call__(self, *args: tuple[Any], **kwargs):
        """
        Template method for kernel execution orchestration.

        Handles common flow:
        1. Extract kwargs and prepare arguments
        2. Normalize sizes
        3. Execute kernel (backend-specific)
        4. Handle async vs sync completion
        5. Track performance

        With ``async_exec=True`` the call returns None at once, and the kernel
        manager holds the call's device buffers until ``wait_all()``.
        """
        # Common pre-processing
        self.kernel_manager.calls += 1
        t = time.time()

        # Extract standard kwargs
        self.global_size = kwargs.pop("global_size", None)
        self.local_size = kwargs.pop("local_size", None)
        async_exec = kwargs.pop("async_exec", self.kernel_manager._default_async)
        resident_arrays = kwargs.pop("resident", None)

        # float2/float4 arrays as one vector per element, so sizes and dispatch count vectors (B24)
        args = self._as_vectors(args, resident_arrays)
        # Store args for use in hooks; cleared in the finally (#100)
        self._current_args = args
        try:
            # Prepare arguments
            prepared_args = self.prepare_arguments(
                args, resident_arrays=resident_arrays
            )

            # Normalize sizes to tuples (backend-specific normalization in subclass)
            self._normalize_sizes()

            # Backend-specific kernel execution
            self._execute_kernel_with_args(prepared_args, args, kwargs)

            # Handle async vs sync completion
            if async_exec:
                self._handle_async_completion()
                # Hold the call's device buffers (not its arrays) until wait_all():
                # the manager may drop a temporary's or out_like's buffer while the
                # kernel is still queued.
                self.kernel_manager._inflight.append(prepared_args)
                self.kernel_manager.runtime += time.time() - t
                return None  # Can't return results yet - kernel still executing
            else:
                self._handle_sync_completion(kwargs)
                rval = self.prepare_return()
                self.kernel_manager.runtime += time.time() - t
                return rval
        finally:
            self._current_args = None
            self.returns = []

    @abstractmethod
    def _normalize_sizes(self):
        """
        Normalize global_size and local_size to appropriate format.

        OpenCL/CUDA: Convert to tuples if not already
        Metal: Convert to 3D grid format
        """
        pass

    @abstractmethod
    def _execute_kernel_with_args(self, prepared_args, original_args, extra_kwargs):
        """
        Execute the kernel with prepared arguments.

        This is the core backend-specific execution logic.

        Args:
            prepared_args: Arguments prepared by prepare_arguments()
            original_args: Original Python arguments (for error messages)
            extra_kwargs: Any remaining kwargs (e.g., 'poll' for OpenCL)
        """
        pass

    @abstractmethod
    def _handle_async_completion(self):
        """
        Handle completion in async mode (track event/buffer for later wait).

        OpenCL: Append self.evt to pending_events
        Metal: Track cmd_buffer
        CUDA: Track stream
        """
        pass

    @abstractmethod
    def _handle_sync_completion(self, extra_kwargs):
        """
        Handle completion in sync mode (wait for kernel to finish).

        Args:
            extra_kwargs: Remaining kwargs (e.g., 'poll' for OpenCL)

        OpenCL: self.evt.wait() or polling
        Metal: Implicit sync
        CUDA: self.stream.synchronize()
        """
        pass
