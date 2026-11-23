# DeepRig Input Adapter Simulation

This folder contains the input preprocessing adapter and a small runnable demo.

## Run

Install the packages listed in `requirements.txt`, then run:

```bash
python try_input_adapter.py
```

The demo uses a generated image by default. To preprocess a real image:

```bash
python try_input_adapter.py --image /path/to/image.jpg --model resnet50
```

Choose any model key in `model_registry.json`, such as `resnet18`, `resnet50`,
`mobilenet_v3`, `efficientnet_b0`, or `vgg16`. The first run may download the
selected torchvision pretrained weights to obtain that weight preset's official
preprocessing configuration.

## Files

- `try_input_adapter.py`: demo entry point
- `input_preprocessing_adapter.py`: image conversion, resize/crop, and normalization
- `deeprig_model_registry.py`: loads the model configuration
- `model_registry.json`: editable model and weight preset list
