"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("mvtsa.preprocessing", "Preprocessing",
     "Scaling, resampling, missing values, smoothing, derivatives, lag matrices, delay embedding and Kalman smoothing."),
    ("mvtsa.representation", "Representations",
     "PCA and probabilistic PCA models, recursive PCA, similarity factors, SPD geometry, piecewise and symbolic "
     "approximations, qualitative episodes, features and path signatures, graphs, images and matrix profiles."),
    ("mvtsa.segmentation", "Segmentation",
     "Segment costs and search strategies, latent-variable, fuzzy and Fisher-information segmentation, "
     "Bayesian, HMM, profile, state, predictive, consensus and on-line segmenters, model selection."),
    ("mvtsa.warping", "Warping and elastic similarity",
     "DTW and its variants, edit and kernel measures, soft-DTW, correlation-based and segment-level warping, "
     "episode alignment, averaging, diagnostics and learning."),
    ("mvtsa.distances", "Distances", "The distance registry and pairwise distance matrices of collections."),
    ("mvtsa.clustering", "Clustering",
     "Partitional, hierarchical, spectral, density-based, consensus, feature-based, segment and trajectory clustering."),
    ("mvtsa.evaluation", "Evaluation and validation",
     "Segmentation and clustering metrics, retrieval curves, stability, sensitivity, statistical tests and benchmarks."),
    ("mvtsa.simplify", "Simplification", "Merging, pruning and reducing segmentations and models; compression."),
    ("mvtsa.explain", "Explanation", "Variable contributions, segment tables, rules for states and transition networks."),
    ("mvtsa.mlops", "Model operations",
     "Configurations, pipelines, model files and registry, experiment tracking, data contracts, drift monitoring, model cards."),
    ("mvtsa.io", "Import and export", "pandas, long-format tables, JSON segmentations, ruptures and other formats."),
    ("mvtsa.viz", "Visualization", "Matplotlib views of series, segmentations, alignments, clusterings, representations and evaluations."),
    ("mvtsa.datasets", "Data sets", "Generators, process simulators, bundled UEA & UCR collections and fetchers."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "data"


def main():
    index = ["API reference", "=" * 13, "",
             "The public API of ``mvtsa`` by module. A *series* is an array of shape ``(T, n)`` (a 1-D array is a "
             "univariate series), a *collection* a list of series of possibly different lengths, and every "
             "segmenter returns a :class:`mvtsa.Segmentation`. The notation is the one of the :doc:`book <../book>`.",
             "", ".. toctree::", "   :maxdepth: 1", "", "   core"]
    core = ["Core objects", "=" * 12, "", ".. currentmodule:: mvtsa", "",
            "The segmentation container and the top-level shortcuts.", "", ".. autosummary::",
            "   :toctree: generated/", "", "   Segmentation", "   segment", "   pairwise_distances",
            "   as_series", "   as_collection", ""]
    (ROOT / "core.rst").write_text("\n".join(core))
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = [n for n in getattr(mod, "__all__", []) if not (modname != "mvtsa" and n == "Segmentation")]
        classes = [n for n in names if kind(getattr(mod, n)) == "class"]
        funcs = [n for n in names if kind(getattr(mod, n)) == "function"]
        data = [n for n in names if kind(getattr(mod, n)) == "data"]
        slug = modname.split(".")[-1]
        lines = [f"{title}", "=" * len(title), "", f".. currentmodule:: {modname}", "",
                 f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, items, tmpl in [("Classes", classes, "autosummary/class.rst"),
                                     ("Functions", funcs, "autosummary/function.rst"), ("Constants", data, None)]:
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/"]
            if tmpl:
                lines.append(f"   :template: {tmpl}")
            lines.append("")
            lines += [f"   {n}" for n in items]
            lines.append("")
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


if __name__ == "__main__":
    main()
