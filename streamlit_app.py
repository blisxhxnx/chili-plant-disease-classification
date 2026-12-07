import os
import json
import io
import numpy as np
import cv2
import torch
import streamlit as st

# Paths – adjust if you change outputs or data roots
DEFAULT_OUTPUTS = "outputs/exp_chili"


@st.cache_resource(show_spinner=False)
def load_artifacts(outputs_dir: str):
    artifacts_dir = os.path.join(outputs_dir, "artifacts")
    best_path = os.path.join(artifacts_dir, "best.pt")
    classes_path = os.path.join(artifacts_dir, "classes.json")
    stats_path = os.path.join(artifacts_dir, "class_color_stats.json")
    if not (os.path.exists(best_path) and os.path.exists(classes_path) and os.path.exists(stats_path)):
        return None, None, None
    classes = json.load(open(classes_path))['classes']
    ckpt = torch.load(best_path, map_location="cpu")
    model_name = ckpt.get("model", "small")

    # Define exact SmallCNN as in training script
    from torch import nn
    class SmallCNN(nn.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1,1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            return self.classifier(x)

    try:
        import torchvision.models as tv_models
    except Exception:
        tv_models = None

    def build_model(num_classes: int, name: str):
        if name == "resnet18" and tv_models is not None:
            m = tv_models.resnet18(weights=None)
            in_f = m.fc.in_features
            m.fc = nn.Linear(in_f, num_classes)
            return m
        return SmallCNN(num_classes=num_classes)

    # Try loading with recorded model name; if it fails, try the other
    candidates = [model_name, ("resnet18" if model_name != "resnet18" else "small")]
    last_error = None
    for name in candidates:
        try:
            model = build_model(num_classes=len(classes), name=name)
            # Check if the model is ResNet18 but saved state dict has different keys
            if name == "resnet18" and any(k.startswith("layer") for k in ckpt["state_dict"].keys()):
                # Direct load for ResNet18
                model.load_state_dict(ckpt["state_dict"])
            else:
                # For SmallCNN or other models
                model.load_state_dict(ckpt["state_dict"])
            model.eval()
            stats = json.load(open(stats_path))
            return model, classes, stats
        except Exception as e:
            last_error = e
            continue
    
    # If all attempts fail, try loading ResNet18 directly without build_model
    if tv_models is not None:
        try:
            model = tv_models.resnet18(weights=None)
            in_f = model.fc.in_features
            
            # Handle the specific key mismatch issue
            state_dict = ckpt["state_dict"]
            if "fc.1.weight" in state_dict and "fc.weight" not in state_dict:
                # Create a sequential FC layer to match the saved weights
                model.fc = nn.Sequential(
                    nn.Linear(in_f, len(classes))
                )
                # Rename keys to match the expected format
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k == "fc.1.weight":
                        new_state_dict["fc.0.weight"] = v
                    elif k == "fc.1.bias":
                        new_state_dict["fc.0.bias"] = v
                    else:
                        new_state_dict[k] = v
                model.load_state_dict(new_state_dict)
            else:
                # Standard loading
                model.fc = nn.Linear(in_f, len(classes))
                model.load_state_dict(state_dict)
                
            model.eval()
            stats = json.load(open(stats_path))
            return model, classes, stats
        except Exception as e:
            last_error = e
    
    # If all attempts fail
    st.error(f"Failed to load model weights: {last_error}")
    return None, None, None


def preprocess_image_bytes(file_bytes: bytes, image_size: int = 224):
    file_arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(file_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to read uploaded image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_disp = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
    img_res = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = img_res.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    x = torch.from_numpy(arr).unsqueeze(0)
    return x, img_disp


def data_driven_recommendation_from_stats(img_rgb: np.ndarray, predicted_class: str, class_stats: dict):
    arr = img_rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    feats = {
        "mean_r": float(np.mean(r)),
        "mean_g": float(np.mean(g)),
        "mean_b": float(np.mean(b)),
        "green_ratio": float((np.mean(g) + 1e-6) / (((np.mean(r) + np.mean(b)) / 2) + 1e-6)),
    }
    healthy = class_stats.get("healthy") or class_stats.get(predicted_class)
    if healthy is None:
        return {"pesticide": 0.0, "fertilizer": 0.0, "water": 0.0}
    z_green = abs((feats["green_ratio"] - healthy["mean_green_ratio"]) / healthy["std_green_ratio"])
    img_brightness = (feats["mean_r"] + feats["mean_g"] + feats["mean_b"]) / 3.0
    z_bright = abs((img_brightness - healthy["mean_brightness"]) / healthy["std_brightness"])
    severity = float(np.tanh(0.5 * (z_green + 0.5 * z_bright)))
    cls = (predicted_class or "").lower()
    w_pest = 1.0 if cls in ["whitefly", "leaf curl", "leaf spot"] else 0.2
    w_fert = 1.0 if cls in ["yellowish"] else 0.2
    water_score = float(np.tanh(0.7 * z_bright))
    
    # Calculate intensity scores
    pesticide_score = float(np.clip(severity * w_pest, 0.0, 1.0))
    fertilizer_score = float(np.clip(severity * w_fert, 0.0, 1.0))
    water_score = float(np.clip(water_score, 0.0, 1.0))
    
    # Calculate specific amounts based on disease type and severity
    pesticide_type = "None"
    if cls == "whitefly":
        pesticide_type = "Neem oil"
        pesticide_amount = f"{int(pesticide_score * 15)} ml per liter"
    elif cls == "leaf curl":
        pesticide_type = "Imidacloprid"
        pesticide_amount = f"{int(pesticide_score * 5)} ml per liter"
    elif cls == "leaf spot":
        pesticide_type = "Copper fungicide"
        pesticide_amount = f"{int(pesticide_score * 10)} g per liter"
    else:
        pesticide_amount = "Not required"
    
    # Fertilizer recommendations
    if cls == "yellowish":
        fertilizer_type = "NPK 20-20-20"
        fertilizer_amount = f"{int(fertilizer_score * 10)} g per plant"
    else:
        fertilizer_type = "Balanced NPK"
        fertilizer_amount = f"{int(fertilizer_score * 5)} g per plant"
    
    # Water recommendations based on brightness and disease
    water_amount = f"{int(water_score * 500)} ml per plant"
    
    return {
        "pesticide": pesticide_score,
        "fertilizer": fertilizer_score,
        "water": water_score,
        "pesticide_type": pesticide_type,
        "pesticide_amount": pesticide_amount,
        "fertilizer_type": fertilizer_type,
        "fertilizer_amount": fertilizer_amount,
        "water_amount": water_amount
    }


def main():
    st.set_page_config(page_title="Chili Disease Detector", layout="centered")
    st.title("Chili Plant Disease Classifier")
    st.caption("Upload a leaf image to get predictions and care recommendations.")

    outputs_dir = st.text_input("Outputs directory with artifacts", value=DEFAULT_OUTPUTS)
    threshold = st.slider("Confidence threshold for 'Not a chili leaf'", min_value=0.3, max_value=0.9, value=0.6, step=0.05)
    with st.spinner("Loading model and artifacts..."):
        model, classes, stats = load_artifacts(outputs_dir)
    if model is None:
        st.error("Artifacts not found. Please run training first.")
        st.stop()

    uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            x, img_disp = preprocess_image_bytes(uploaded.read(), image_size=224)
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
                pred_class = classes[pred_idx]
        except Exception as e:
            st.error(f"Failed to process image: {e}")
            st.stop()

        st.image(img_disp, caption="Uploaded image", use_container_width=True)
        st.subheader("Prediction")
        top_prob = float(probs[pred_idx])
        if top_prob < threshold:
            st.warning("This does not appear to be a chili leaf (low confidence).")
            st.write(f"Top class guess: {pred_class} ({top_prob*100:.2f}%), but below threshold {threshold*100:.0f}%.")
        else:
            st.write(f"Predicted class: **{pred_class}**")
            st.progress(top_prob)

        st.subheader("Class probabilities")
        prob_rows = sorted([(classes[i], float(p)) for i, p in enumerate(probs)], key=lambda r: r[1], reverse=True)
        for cls_name, p in prob_rows:
            st.write(f"{cls_name}: {p*100:.2f}%")
            st.progress(p)

        if top_prob >= threshold:
            st.subheader("Care recommendations")
            recs = data_driven_recommendation_from_stats(img_disp, pred_class, stats)
            
            # Display treatment intensity scores
            st.write("##### Treatment intensity")
            col1, col2, col3 = st.columns(3)
            col1.metric("Pesticide", f"{recs['pesticide']*100:.0f}%")
            col2.metric("Fertilizer", f"{recs['fertilizer']*100:.0f}%")
            col3.metric("Water", f"{recs['water']*100:.0f}%")
            
            # Display specific recommendations
            st.write("##### Specific recommendations")
            st.markdown(f"""
            | Treatment | Type | Amount |
            | --- | --- | --- |
            | Pesticide | {recs['pesticide_type']} | {recs['pesticide_amount']} |
            | Fertilizer | {recs['fertilizer_type']} | {recs['fertilizer_amount']} |
            | Water | Water | {recs['water_amount']} |
            """)

        st.info("Tip: If accuracy seems low, retrain with pretrained ResNet18 and more epochs.")


if __name__ == "__main__":
    main()


