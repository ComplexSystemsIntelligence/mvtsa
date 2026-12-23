> File-based model registry. Layout: root/<name>/v<k>/ (model directories) and root/index.json. Registered versions as a pandas DataFrame. Move a version to a stage; a previous production version is archived.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.ModelRegistry.html

# mvtsa.mlops.ModelRegistry

classmvtsa.mlops.ModelRegistry(*root='mvtsa_registry'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ModelRegistry)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

File-based model registry.

Layout: `root/<name>/v<k>/` (model directories) and `root/index.json`.

Examples

```
>>> import tempfile
>>> from mvtsa.segmentation import PELT
>>> reg = ModelRegistry(tempfile.mkdtemp())
>>> reg.register("line3", PELT("l2"), metrics={"f1": 0.9})
1
>>> reg.latest("line3")["version"]
1

```

list(*name=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ModelRegistry.list)

Registered versions as a pandas DataFrame.

promote(*name*, *version*, *stage='production'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ModelRegistry.promote)

Move a version to a stage; a previous production version is archived.

register(*name*, *model*, *data=None*, *metrics=None*, *tags=None*, *stage='staging'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ModelRegistry.register)

Store a new version; returns its number.

## Examples using `mvtsa.mlops.ModelRegistry`

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model
