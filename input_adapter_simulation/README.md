# DeepRig Input Preprocessing

This folder contains the preprocessing library used by the Experiment Lab.
Dashboard tests also use it to verify that ViT preprocessing matches the Lab.
The standalone preview demo has been removed.

## Files

- `input_preprocessing_adapter.py`: image conversion, resize/crop, and normalization
- `deeprig_model_registry.py`: loads the model configuration
- `model_registry.json`: editable model and weight preset list

Resolving a weight preset's preprocessing metadata does not download model weights.
Run the preprocessing checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest deeprig/tests/test_vit.py -q
```
