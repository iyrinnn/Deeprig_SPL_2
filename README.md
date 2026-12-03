# DeepRig

DeepRig lets you run two image models on the same CIFAR-10 split and see how
they compare. Pick the models in the browser, follow their progress, and compare
test accuracy and timing when both finish.

The web app uses React and FastAPI. The Python runner prepares images for each
model and gives each classifier a 512-feature input.

[Run DeepRig locally](web/README.md) · [Saved CIFAR-10 results](cifar10_adapter_results.json)
