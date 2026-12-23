> ndarray(shape, dtype=None, buffer=None, offset=0, strides=None, order=None) – ndarray(shape, dtype=np.float64, buffer=None, offset=0, strides=None, order=None)

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.QTA_SUBSTITUTION.html

# mvtsa.representation.QTA_SUBSTITUTION

mvtsa.representation.QTA_SUBSTITUTION=array([[10.,0.,0.,4.,6.,0.,2.],[0.,10.,4.,0.,0.,6.,2.],[0.,4.,10.,0.,0.,6.,2.],[4.,0.,0.,10.,6.,0.,2.],[6.,0.,0.,6.,10.,0.,2.],[0.,6.,6.,0.,0.,10.,2.],[2.,2.,2.,2.,2.,2.,10.]])

ndarray(shape, dtype=None, buffer=None, offset=0, strides=None, order=None) –

ndarray(shape, dtype=np.float64, buffer=None, offset=0, strides=None, order=None)

An array object represents a multidimensional, homogeneous array of fixed-size items. An associated data-type object describes the format of each element in the array (its byte-order, how many bytes it occupies in memory, whether it is an integer, a floating point number, or something else, etc.)

Arrays should be constructed using array, zeros or empty (refer to the See Also section below). The parameters given here refer to a low-level method (ndarray(…)) for instantiating an array.

For more information, refer to the numpy module and examine the methods and attributes of an array.

Parameters:

**(for the __new__ method; see Notes below)**

**shape**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``ints`

Shape of created array.

**dtype**data-type, `optional`

Any object that can be interpreted as a numpy data type. Default is numpy.float64.

**buffer**[`object`](https://docs.python.org/3/builtins/functions.html#object)`exposing``buffer``interface`, `optional`

Used to fill the array with data.

**offset**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Offset of array data in buffer.

**strides**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``ints`, `optional`

Strides of data in memory.

**order**{‘C’, ‘F’}, `optional`

Row-major (C-style) or column-major (Fortran-style) order.

Attributes:

**T**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

Transpose of the array.

**data**`buffer`

The array’s elements, in memory.

**dtype**`dtype`[`object`](https://docs.python.org/3/builtins/functions.html#object)

Describes the format of the elements in the array.

**flags**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Dictionary containing information related to memory use, e.g., ‘C_CONTIGUOUS’, ‘OWNDATA’, ‘WRITEABLE’, etc.

**flat**[`numpy.flatiter`](https://numpy.org/doc/stable/reference/generated/numpy.flatiter.html#numpy.flatiter)[`object`](https://docs.python.org/3/builtins/functions.html#object)

Flattened version of the array as an iterator. The iterator allows assignments, e.g., `x.flat=3` (See ndarray.flat for assignment examples; TODO).

**imag**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

Imaginary part of the array.

**real**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

Real part of the array.

**size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of elements in the array.

**itemsize**[`int`](https://docs.python.org/3/builtins/functions.html#int)

The memory use of each array element in bytes.

**nbytes**[`int`](https://docs.python.org/3/builtins/functions.html#int)

The total number of bytes required to store the array data, i.e., `itemsize*size`.

**ndim**[`int`](https://docs.python.org/3/builtins/functions.html#int)

The array’s number of dimensions.

**shape**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``ints`

Shape of the array.

**strides**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``ints`

The step-size required to move from one element to the next in memory. For example, a contiguous `(3,4)` array of type `int16` in C-order has strides `(8,2)`. This implies that to move from element to element in memory requires jumps of 2 bytes. To move from row-to-row, one needs to jump 8 bytes at a time (`2*4`).

**ctypes**[`ctypes`](https://docs.python.org/3/library/ctypes.html#module-ctypes)[`object`](https://docs.python.org/3/builtins/functions.html#object)

Class containing properties of the array needed for interaction with ctypes.

**base**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

If the array is a view into another array, that array is its base (unless that array is also a view). The base array is where the array data is actually stored.

See also

[`array`](https://docs.python.org/3/library/array.html#module-array)

Construct an array.

`zeros`

Create an array, each element of which is zero.

`empty`

Create an array, but leave its allocated memory unchanged (i.e., it contains “garbage”).

`dtype`

Create a data-type.

[`numpy.typing.NDArray`](https://numpy.org/doc/stable/reference/typing.html#numpy.typing.NDArray)

An ndarray alias [generic](https://docs.python.org/3/glossary.html#term-generic-type) w.r.t. its dtype.type <numpy.dtype.type>.

Notes

There are two modes of creating an array using `__new__`:

1. If buffer is None, then only shape, dtype, and order are used.

2. If buffer is an object exposing the buffer interface, then all keywords are interpreted.

No `__init__` method is needed because the array is fully initialized after the `__new__` method.

Examples

These examples illustrate the low-level ndarray constructor. Refer to the See Also section above for easier ways of constructing an ndarray.

First mode, buffer is None:

```
>>> import numpy as np
>>> np.ndarray(shape=(2,2), dtype=np.float64, order='F')
array([[0.0e+000, 0.0e+000], # random
       [     nan, 2.5e-323]])

```

Second mode:

```
>>> np.ndarray((2,), buffer=np.array([1,2,3]),
...            offset=np.int_().itemsize,
...            dtype=np.int_) # offset = 1*itemsize, i.e. skip first element
array([2, 3])

```
