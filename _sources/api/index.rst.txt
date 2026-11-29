API reference
=============

The public API of ``mvtsa`` by module. A *series* is an array of shape ``(T, n)`` (a 1-D array is a univariate series), a *collection* a list of series of possibly different lengths, and every segmenter returns a :class:`mvtsa.Segmentation`. The notation is the one of the :doc:`book <../book>`.

.. toctree::
   :maxdepth: 1

   core
   preprocessing
   representation
   segmentation
   warping
   distances
   clustering
   evaluation
   simplify
   explain
   mlops
   io
   viz
   datasets
