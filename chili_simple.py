 import os
 import argparse
 from typing import List, Dict
 
 import cv2
 import numpy as np
 import pandas as pd
 import matplotlib.pyplot as plt
 import seaborn as sns
 
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.model_selection import train_test_split
 from sklearn.metrics import classification_report, confusion_matrix
 
 
 def ensure_dir(path: str) -> None:
 	os.makedirs(path, exist_ok=True)
 
 
 def default_recommendations(class_name: str) -> Dict[str, str]:
 	recs = {
 		"healthy": {"water": "regular", "fertilizer": "balanced low", "pesticide": "none"},
 		"leaf curl": {"water": "avoid overwatering", "fertilizer": "reduce N, add K", "pesticide": "insecticide"},
 		"leaf spot": {"water": "avoid leaf wetness", "fertilizer": "balanced", "pesticide": "fungicide"},
 		"whitefly": {"water": "regular", "fertilizer": "standard", "pesticide": "insecticide"},
 		"yellowish": {"water": "moderate", "fertilizer": "N-rich / iron", "pesticide": "check pests"},
 	}
 	return recs.get(class_name.lower(), {"water": "", "fertilizer": "", "pesticide": ""})
 
 
 def find_classes(root: str) -> List[str]:
 	return [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
 
 
 def compute_color_stats(path: str) -> Dict[str, float]:
 	img = cv2.imread(path, cv2.IMREAD_COLOR)
 	if img is None:
 		raise RuntimeError(f"Failed to read {path}")
 	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
 	arr = img.astype(np.float32)/255.0
 	r, g, b = arr[...,0], arr[...,1], arr[...,2]
 	return {
 		"mean_r": float(np.mean(r)),
 		"mean_g": float(np.mean(g)),
 		"mean_b": float(np.mean(b)),
 		"std_r": float(np.std(r)),
 		"std_g": float(np.std(g)),
 		"std_b": float(np.std(b)),
 		"green_ratio": float((np.mean(g)+1e-6)/(((np.mean(r)+np.mean(b))/2)+1e-6)),
 		"rg_ratio": float((np.mean(r)+1e-6)/(np.mean(g)+1e-6)),
 		"gb_ratio": float((np.mean(g)+1e-6)/(np.mean(b)+1e-6)),
 	}
 
 
 def load_dataset(root: str) -> pd.DataFrame:
 	rows = []
 	classes = find_classes(root)
 	for cls in classes:
 		cls_dir = os.path.join(root, cls)
 		for fname in os.listdir(cls_dir):
 			if not fname.lower().endswith((".jpg",".jpeg",".png")):
 				continue
 			path = os.path.join(cls_dir, fname)
 			feat = compute_color_stats(path)
 			feat.update({"class": cls, "image_path": path})
 			rows.append(feat)
 	return pd.DataFrame(rows)
 
 
 def train_and_eval(train_dir: str, val_dir: str, outputs: str) -> None:
 	ensure_dir(outputs)
 	fig_dir = os.path.join(outputs, "figures")
 	ensure_dir(fig_dir)
 	artifacts_dir = os.path.join(outputs, "artifacts")
 	ensure_dir(artifacts_dir)
 
 	print("Loading data...")
 	train_df = load_dataset(train_dir)
 	val_df = load_dataset(val_dir)
 
 	# Save feature CSVs
 	train_df.to_csv(os.path.join(artifacts_dir, "train_features.csv"), index=False)
 	val_df.to_csv(os.path.join(artifacts_dir, "val_features.csv"), index=False)
 
 	# EDA: correlation heatmap
 	feat_cols = [c for c in train_df.columns if c not in ["class","image_path"]]
 	corr = train_df[feat_cols].corr()
 	plt.figure(figsize=(8,6))
 	sns.heatmap(corr, cmap="coolwarm", center=0)
 	plt.title("Color Feature Correlation (Train)")
 	plt.tight_layout()
 	plt.savefig(os.path.join(fig_dir, "correlation_heatmap.png"), dpi=150)
 	plt.close()
 
 	# Prepare X,y
 	classes = sorted(train_df["class"].unique().tolist())
 	class_to_idx = {c:i for i,c in enumerate(classes)}
 	X_train = train_df[feat_cols].values
 	y_train = train_df["class"].map(class_to_idx).values
 	X_val = val_df[feat_cols].values
 	y_val = val_df["class"].map(class_to_idx).values
 
 	print("Training RandomForest...")
 	clf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
 	clf.fit(X_train, y_train)
 
 	print("Evaluating...")
 	val_pred = clf.predict(X_val)
 	cm = confusion_matrix(y_val, val_pred)
 	report = classification_report(y_val, val_pred, target_names=classes, output_dict=False)
 	print(report)
 
 	# Save metrics and CM
 	with open(os.path.join(artifacts_dir, "classification_report_val.txt"), "w") as f:
 		f.write(report)
 	plt.figure(figsize=(6,5))
 	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
 	plt.title("Confusion Matrix (Val)")
 	plt.xlabel("Pred")
 	plt.ylabel("True")
 	plt.tight_layout()
 	plt.savefig(os.path.join(fig_dir, "confusion_matrix_val.png"), dpi=150)
 	plt.close()
 
 	# Save model (pickle)
 	import joblib
 	joblib.dump({"model": clf, "classes": classes, "feat_cols": feat_cols}, os.path.join(artifacts_dir, "rf_model.joblib"))
 	print("Done.")
 
 
 def predict_image(model_path: str, image_path: str) -> None:
 	import joblib
 	obj = joblib.load(model_path)
 	clf = obj["model"]
 	classes = obj["classes"]
 	feat_cols = obj["feat_cols"]
 	feat = compute_color_stats(image_path)
 	X = np.array([[feat[c] for c in feat_cols]], dtype=np.float32)
 	idx = int(clf.predict(X)[0])
 	cls = classes[idx]
 	print(f"Predicted class: {cls}")
 	rec = default_recommendations(cls)
 	print("Recommendations:")
 	for k,v in rec.items():
 		print(f"  {k}: {v}")
 
 
 def main():
 	parser = argparse.ArgumentParser(description="Simple chili plant disease classifier (OpenCV + RandomForest)")
 	parser.add_argument("mode", choices=["train","predict"], help="train or predict")
 	parser.add_argument("--data_root", type=str, default="Chili_Plant_Disease")
 	parser.add_argument("--outputs", type=str, default="outputs/exp_chili_simple")
 	parser.add_argument("--image", type=str, default="")
 	args = parser.parse_args()
 
 	if args.mode == "train":
 		train_dir = os.path.join(args.data_root, "train")
 		val_dir = os.path.join(args.data_root, "val")
 		train_and_eval(train_dir, val_dir, args.outputs)
 	else:
 		model_path = os.path.join(args.outputs, "artifacts", "rf_model.joblib")
 		if not args.image:
 			raise SystemExit("--image path is required in predict mode")
 		predict_image(model_path, args.image)
 
 
 if __name__ == "__main__":
 	main()
 

