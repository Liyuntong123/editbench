# Method plugin example

This example applies a small pixel transformation so you can verify registration and output with no model downloads. From the repository root, run:

    PYTHONPATH=examples editbench edit --config examples/example_method.yaml \
      --image input.png --source "example source" --target "example target" \
      --output runs/example.png

Create an importable module for your editing method, set the YAML's plugin to its module name, and use the same config in your benchmark experiment.
