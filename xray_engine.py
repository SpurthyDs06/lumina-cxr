import os
import cv2
import numpy as np

USE_MULTILABEL = os.getenv("USE_MULTILABEL", "0") == "1"

if USE_MULTILABEL:
    import torch
    import torchxrayvision as xrv

    print("🎯 Loading TorchXRayVision multi-label model...")
    xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all")
    xrv_model.eval()
    _crop = xrv.datasets.XRayCenterCrop()
    _resize = xrv.datasets.XRayResizer(224)

    def predict_disease(input_image):
        if input_image is None:
            return "Please upload a valid chest X-Ray image."
        img = np.array(input_image.convert("L"), dtype=np.float32)
        img = xrv.datasets.normalize(img, 255)  # scale to [-1024, 1024]
        img = img[None, ...]                    # [1, H, W]
        img = _resize(_crop(img))
        tensor = torch.from_numpy(img).unsqueeze(0)  # [1, 1, 224, 224]
        with torch.no_grad():
            outputs = xrv_model(tensor)[0].detach().numpy()
        # Rename Effusion -> Pleural Effusion for clarity in the UI
        results = {}
        for label, score in zip(xrv_model.pathologies, outputs):
            if np.isnan(score):
                continue
            name = "Pleural Effusion" if label == "Effusion" else label.replace("_", " ")
            results[name] = float(np.clip(score, 0.0, 1.0))
        return results

else:
    import tensorflow as tf

    MODEL_PATH = "lumina_cxr_precision.h5"
    if os.path.exists(MODEL_PATH):
        print("🎯 Loading production weights into Lumina CXR Engine...")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print(f"⚠️ {MODEL_PATH} not found in this folder.")

    CLASSES = ["Normal", "Pneumonia"]

    def preprocess_xray(pil_image):
        img_array = np.array(pil_image)
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        resized_img = cv2.resize(img_array, (224, 224))
        normalized_img = resized_img.astype("float32") / 255.0
        return np.expand_dims(normalized_img, axis=0)

    def predict_disease(input_image):
        if input_image is None:
            return "Please upload a valid chest X-Ray image."
        processed_data = preprocess_xray(input_image)
        predictions = model.predict(processed_data)[0]
        return {CLASSES[i]: float(predictions[i]) for i in range(len(CLASSES))}
