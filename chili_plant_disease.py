import os
import json
import argparse
from typing import List, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# Optional: torchvision for ResNet18
try:
	import torchvision.models as tv_models
except Exception:
	tv_models = None


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def find_classes(root: str) -> Tuple[List[str], Dict[str, int]]:
	classes = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
	class_to_idx = {c: i for i, c in enumerate(classes)}
	return classes, class_to_idx


def _augment_opencv(img: np.ndarray) -> np.ndarray:
	# img: uint8 RGB
	# horizontal flip
	if np.random.rand() < 0.5:
		img = cv2.flip(img, 1)
	# vertical flip (useful for plant diseases that can appear in any orientation)
	if np.random.rand() < 0.3:
		img = cv2.flip(img, 0)
	# rotations with wider range
	if np.random.rand() < 0.7:
		angle = np.random.uniform(-30, 30)
		h, w = img.shape[:2]
		M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
		img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
	# random brightness/contrast with wider range
	if np.random.rand() < 0.8:
		alpha = np.random.uniform(0.7, 1.3)  # contrast
		beta = np.random.uniform(-30, 30)    # brightness
		img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
	# HSV jitter (mainly hue/saturation) with stronger effect
	if np.random.rand() < 0.7:
		hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
		hsv[...,0] = (hsv[...,0] + np.random.uniform(-15, 15)) % 180
		hsv[...,1] = np.clip(hsv[...,1] * np.random.uniform(0.7, 1.3), 0, 255)
		hsv[...,2] = np.clip(hsv[...,2] * np.random.uniform(0.8, 1.2), 0, 255)
		img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
	# random crop and resize back with more variation
	if np.random.rand() < 0.7:
		h, w = img.shape[:2]
		crop_scale = np.random.uniform(0.75, 1.0)
		ch, cw = int(h*crop_scale), int(w*crop_scale)
		y0 = np.random.randint(0, h - ch + 1)
		x0 = np.random.randint(0, w - cw + 1)
		img = img[y0:y0+ch, x0:x0+cw]
		img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
	# Gaussian blur to simulate focus issues
	if np.random.rand() < 0.3:
		kernel_size = np.random.choice([3, 5])
		img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
	# Add slight noise
	if np.random.rand() < 0.3:
		noise = np.random.normal(0, 5, img.shape).astype(np.int8)
		img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
	return img


class OpenCVDataset(Dataset):
	def __init__(self, root_dir: str, image_size: int = 224, train: bool = False):
		self.root_dir = root_dir
		self.classes, self.class_to_idx = find_classes(root_dir)
		self.samples: List[Tuple[str, int]] = []
		for cls in self.classes:
			cls_dir = os.path.join(root_dir, cls)
			for fname in os.listdir(cls_dir):
				if fname.lower().endswith((".jpg", ".jpeg", ".png")):
					self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls]))
		self.image_size = image_size
		self.train = train

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
		path, target = self.samples[idx]
		img = cv2.imread(path, cv2.IMREAD_COLOR)
		if img is None:
			raise RuntimeError(f"Failed to read image: {path}")
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
		if self.train:
			img = _augment_opencv(img)
		img_f = img.astype(np.float32) / 255.0
		mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
		std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
		img_f = (img_f - mean) / std
		img_f = np.transpose(img_f, (2, 0, 1))
		return torch.from_numpy(img_f), int(target)


def compute_color_stats_cv2(path: str) -> Dict[str, float]:
	img = cv2.imread(path, cv2.IMREAD_COLOR)
	if img is None:
		return {k: np.nan for k in [
			"mean_r","mean_g","mean_b","std_r","std_g","std_b",
			"median_r","median_g","median_b","min_r","min_g","min_b",
			"max_r","max_g","max_b","green_ratio","rg_ratio","gb_ratio"
		]}
	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
	arr = img.astype(np.float32) / 255.0
	r, g, b = arr[...,0], arr[...,1], arr[...,2]
	features = {
		"mean_r": float(np.mean(r)),
		"mean_g": float(np.mean(g)),
		"mean_b": float(np.mean(b)),
		"std_r": float(np.std(r)),
		"std_g": float(np.std(g)),
		"std_b": float(np.std(b)),
		"median_r": float(np.median(r)),
		"median_g": float(np.median(g)),
		"median_b": float(np.median(b)),
		"min_r": float(np.min(r)),
		"min_g": float(np.min(g)),
		"min_b": float(np.min(b)),
		"max_r": float(np.max(r)),
		"max_g": float(np.max(g)),
		"max_b": float(np.max(b)),
		"green_ratio": float((np.mean(g)+1e-6)/(((np.mean(r)+np.mean(b))/2)+1e-6)),
		"rg_ratio": float((np.mean(r)+1e-6)/(np.mean(g)+1e-6)),
		"gb_ratio": float((np.mean(g)+1e-6)/(np.mean(b)+1e-6)),
	}
	return features


def run_eda(train_dir: str, fig_dir: str, artifacts_dir: str) -> pd.DataFrame:
	classes, class_to_idx = find_classes(train_dir)
	records: List[Dict[str, float]] = []
	for cls in classes:
		cls_dir = os.path.join(train_dir, cls)
		for fname in os.listdir(cls_dir):
			if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
				continue
			path = os.path.join(cls_dir, fname)
			feat = compute_color_stats_cv2(path)
			rec = {"class": cls, "image_path": path}
			rec.update(feat)
			records.append(rec)

	df = pd.DataFrame(records)
	ensure_dir(artifacts_dir)
	df.to_csv(os.path.join(artifacts_dir, "color_features.csv"), index=False)

	plt.figure(figsize=(6,4))
	sns.countplot(data=df, x="class", order=classes)
	plt.title("Class distribution (train)")
	plt.xticks(rotation=20)
	plt.tight_layout()
	plt.savefig(os.path.join(fig_dir, "class_distribution.png"), dpi=150)
	plt.close()

	feat_cols = [c for c in df.columns if c not in ["class","image_path"]]
	corr = df[feat_cols].corr()
	plt.figure(figsize=(10,8))
	sns.heatmap(corr, cmap="coolwarm", center=0)
	plt.title("Color feature correlation matrix")
	plt.tight_layout()
	plt.savefig(os.path.join(fig_dir, "feature_correlation.png"), dpi=150)
	plt.close()

	plt.figure(figsize=(7,4))
	sns.boxplot(data=df, x="class", y="green_ratio", order=classes)
	plt.title("Green ratio by class")
	plt.xticks(rotation=20)
	plt.tight_layout()
	plt.savefig(os.path.join(fig_dir, "green_ratio_by_class.png"), dpi=150)
	plt.close()

	return df


class SmallCNN(nn.Module):
	def __init__(self, num_classes: int):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
			nn.BatchNorm2d(64),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),

			nn.Conv2d(64, 128, kernel_size=3, padding=1),
			nn.BatchNorm2d(128),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),

			nn.Conv2d(128, 256, kernel_size=3, padding=1),
			nn.BatchNorm2d(256),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),
            
			nn.Conv2d(256, 512, kernel_size=3, padding=1),
			nn.BatchNorm2d(512),
			nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d((1,1)),
		)
		self.classifier = nn.Sequential(
			nn.Flatten(),
			nn.Linear(512, 256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, 128),
			nn.ReLU(inplace=True),
			nn.Dropout(0.2),
			nn.Linear(128, num_classes),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.features(x)
		return self.classifier(x)


def build_model(num_classes: int, model_name: str = "small", pretrained: bool = True) -> nn.Module:
	if model_name == "resnet18":
		if tv_models is None:
			print("[warn] torchvision not available; falling back to SmallCNN")
			return SmallCNN(num_classes=num_classes)
		m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
		# Add dropout to ResNet18 for better regularization
		in_f = m.fc.in_features
		m.fc = nn.Sequential(
			nn.Dropout(0.3),
			nn.Linear(in_f, num_classes)
		)
		return m
	return SmallCNN(num_classes=num_classes)


def train_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device: str) -> float:
	model.train()
	running = 0.0
	for images, targets in tqdm(loader, desc="train", leave=False):
		images, targets = images.to(device), torch.as_tensor(targets, dtype=torch.long, device=device)
		optimizer.zero_grad()
		outputs = model(images)
		loss = criterion(outputs, targets)
		loss.backward()
		optimizer.step()
		running += loss.item() * images.size(0)
	return running / len(loader.dataset)


def eval_epoch(model: nn.Module, loader: DataLoader, criterion, device: str) -> Tuple[float, np.ndarray, np.ndarray]:
	model.eval()
	running = 0.0
	all_preds: List[int] = []
	all_tgts: List[int] = []
	with torch.no_grad():
		for images, targets in tqdm(loader, desc="eval", leave=False):
			images = images.to(device)
			targets_t = torch.as_tensor(targets, dtype=torch.long, device=device)
			outputs = model(images)
			loss = criterion(outputs, targets_t)
			running += loss.item() * images.size(0)
			preds = torch.argmax(outputs, dim=1).cpu().numpy()
			all_preds.extend(preds.tolist())
			all_tgts.extend(targets)
	avg_loss = running / len(loader.dataset)
	return avg_loss, np.array(all_preds), np.array(all_tgts)


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: str) -> None:
	plt.figure(figsize=(6,5))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
	plt.ylabel("True")
	plt.xlabel("Predicted")
	plt.title("Confusion Matrix")
	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close()


def compute_dataset_stats(train_dir: str, artifacts_dir: str) -> Dict[str, Dict[str, float]]:
	classes, _ = find_classes(train_dir)
	stats: Dict[str, Dict[str, float]] = {}
	records: List[Dict[str, float]] = []
	for cls in classes:
		cls_dir = os.path.join(train_dir, cls)
		feats: List[Dict[str, float]] = []
		for fname in os.listdir(cls_dir):
			if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
				continue
			f = compute_color_stats_cv2(os.path.join(cls_dir, fname))
			feats.append(f)
			rec = {"class": cls, **f}
			records.append(rec)
		if len(feats) == 0:
			continue
		dfc = pd.DataFrame(feats)
		stats[cls] = {
			"mean_green_ratio": float(dfc["green_ratio"].mean()),
			"std_green_ratio": float(dfc["green_ratio"].std(ddof=0) + 1e-6),
			"mean_brightness": float((dfc["mean_r"] + dfc["mean_g"] + dfc["mean_b"]).mean() / 3.0),
			"std_brightness": float((dfc["mean_r"] + dfc["mean_g"] + dfc["mean_b"]).std(ddof=0) / 3.0 + 1e-6),
		}
	if records:
		pd.DataFrame(records).to_csv(os.path.join(artifacts_dir, "train_color_features_by_image.csv"), index=False)
	json.dump(stats, open(os.path.join(artifacts_dir, "class_color_stats.json"), "w"), indent=2)
	return stats


def data_driven_recommendation(image_path: str, predicted_class: str, class_stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
	feats = compute_color_stats_cv2(image_path)
	healthy = class_stats.get("healthy", None)
	pc = class_stats.get(predicted_class, None)
	if healthy is None:
		healthy = pc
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


parser = argparse.ArgumentParser(description="Chili Plant Disease - EDA + Classifier + Data-driven Recommendations")
parser.add_argument("mode", nargs='?', default="train", choices=["train","predict"], help="train: fit model; predict: single image")
parser.add_argument("--data_root", type=str, default="Chili_Plant_Disease", help="Root dir with train/val/test")
parser.add_argument("--outputs", type=str, default="outputs/exp_chili", help="Output directory")
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--image_size", type=int, default=224)
parser.add_argument("--image", type=str, default="", help="Path to image for predict mode")
parser.add_argument("--model", type=str, default="resnet18", choices=["small","resnet18"], help="Backbone model")
parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet pretraining (for resnet18)")
parser.add_argument("--early_patience", type=int, default=7)
args = parser.parse_args()


def main():
	train_dir = os.path.join(args.data_root, "train")
	val_dir = os.path.join(args.data_root, "val")
	test_dir = os.path.join(args.data_root, "test")

	fig_dir = os.path.join(args.outputs, "figures")
	artifacts_dir = os.path.join(args.outputs, "artifacts")
	ensure_dir(args.outputs)
	ensure_dir(fig_dir)
	ensure_dir(artifacts_dir)

	if args.mode == "train":
		print("Running EDA...")
		_ = run_eda(train_dir, fig_dir, artifacts_dir)
		classes, class_to_idx = find_classes(train_dir)
		json.dump({"classes": classes}, open(os.path.join(artifacts_dir, "classes.json"), "w"))
		_ = compute_dataset_stats(train_dir, artifacts_dir)

		print("Preparing datasets...")
		train_ds = OpenCVDataset(train_dir, image_size=args.image_size, train=True)
		val_ds = OpenCVDataset(val_dir, image_size=args.image_size, train=False)
		classes = train_ds.classes
		num_classes = len(classes)

		train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())
		val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

		device = "cuda" if torch.cuda.is_available() else "cpu"
		model = build_model(num_classes=num_classes, model_name=args.model, pretrained=(not args.no_pretrained)).to(device)
		
		# Use weighted cross entropy loss to handle class imbalance
		class_counts = [len(os.listdir(os.path.join(train_dir, cls))) for cls in classes]
		class_weights = torch.FloatTensor([max(class_counts) / count for count in class_counts]).to(device)
		criterion = nn.CrossEntropyLoss(weight=class_weights)
		
		# Use a more robust optimizer with better parameters
		optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4, betas=(0.9, 0.999))
		
		# Use cosine annealing scheduler for better convergence
		scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
			optimizer, T_0=5, T_mult=2, eta_min=args.lr/100
		)

		train_losses: List[float] = []
		val_losses: List[float] = []
		per_epoch_rows: List[Dict[str, float]] = []
		best_val = 1e9
		best_path = os.path.join(artifacts_dir, "best.pt")
		patience = args.early_patience
		no_improve = 0

		print("Training...")
		for epoch in range(1, args.epochs + 1):
			from time import time
			start_t = time()
			tr_loss = train_epoch(model, train_loader, criterion, optimizer, device)
			vl_loss, vl_preds, vl_tgts = eval_epoch(model, val_loader, criterion, device)
			train_losses.append(tr_loss)
			val_losses.append(vl_loss)
			val_acc = float((vl_preds == vl_tgts).mean())
			# detailed metrics (macro-F1)
			try:
				report = classification_report(vl_tgts, vl_preds, output_dict=True, zero_division=0)
				macro_f1 = float(report.get("macro avg", {}).get("f1-score", 0.0))
			except Exception:
				macro_f1 = 0.0
			# current LR
			current_lr = 0.0
			for pg in optimizer.param_groups:
				current_lr = pg.get("lr", 0.0)
				override_lr = current_lr
			# epoch time
			ep_time = time() - start_t
			print(
				f"Epoch {epoch:03d} | "
				f"train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} | val_acc={val_acc*100:.2f}% | "
				f"macro_f1={macro_f1:.4f} | lr={override_lr:.6f} | time={ep_time:.1f}s"
			)
			per_epoch_rows.append({
				"epoch": epoch,
				"train_loss": tr_loss,
				"val_loss": vl_loss,
				"val_acc": val_acc,
				"macro_f1": macro_f1,
				"lr": override_lr,
				"time_sec": ep_time,
			})
			scheduler.step()
			if vl_loss < best_val:
				best_val = vl_loss
				no_improve = 0
				torch.save({"state_dict": model.state_dict(), "classes": classes, "model": args.model}, best_path)
			else:
				no_improve += 1
				if no_improve >= patience:
					print("Early stopping: no improvement")
					break

		# save detailed epoch metrics
		try:
			pd.DataFrame(per_epoch_rows).to_csv(os.path.join(artifacts_dir, "epoch_metrics.csv"), index=False)
		except Exception as e:
			print("[warn] failed to write epoch_metrics.csv:", e)

		plt.figure(figsize=(6,4))
		plt.plot(train_losses, label="train")
		plt.plot(val_losses, label="val")
		plt.title("Loss curves")
		plt.xlabel("Epoch")
		plt.ylabel("Loss")
		plt.legend()
		plt.tight_layout()
		plt.savefig(os.path.join(fig_dir, "loss_curves.png"), dpi=150)
		plt.close()

		print("Evaluating best model on val...")
		ckpt = torch.load(best_path, map_location="cpu")
		# rebuild model accordingly
		model = build_model(num_classes=num_classes, model_name=ckpt.get("model", args.model), pretrained=False).to(device)
		model.load_state_dict(ckpt["state_dict"])
		vl_loss_best, vl_preds, vl_tgts = eval_epoch(model, val_loader, criterion, device)
		cm = confusion_matrix(vl_tgts, vl_preds)
		plot_confusion_matrix(cm, classes, os.path.join(fig_dir, "confusion_matrix_val.png"))
		cls_report = classification_report(vl_tgts, vl_preds, target_names=classes, output_dict=True, zero_division=0)
		json.dump(cls_report, open(os.path.join(artifacts_dir, "classification_report_val.json"), "w"), indent=2)
		final_acc = float((vl_preds == vl_tgts).mean())
		macro_f1_final = float(cls_report.get("macro avg", {}).get("f1-score", 0.0))
		print(f"Best Val Loss: {vl_loss_best:.4f} | Final Val Acc: {final_acc*100:.2f}% | Macro-F1: {macro_f1_final:.4f}")

		# optional: evaluate on test set if present
		if os.path.isdir(test_dir):
			try:
				test_ds = OpenCVDataset(test_dir, image_size=args.image_size, train=False)
				test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())
				_, ts_preds, ts_tgts = eval_epoch(model, test_loader, criterion, device)
				ts_acc = float((ts_preds == ts_tgts).mean())
				print(f"Test Accuracy: {ts_acc*100:.2f}%")
				cm_ts = confusion_matrix(ts_tgts, ts_preds)
				plot_confusion_matrix(cm_ts, classes, os.path.join(fig_dir, "confusion_matrix_test.png"))
				ts_report = classification_report(ts_tgts, ts_preds, target_names=classes, output_dict=True, zero_division=0)
				json.dump(ts_report, open(os.path.join(artifacts_dir, "classification_report_test.json"), "w"), indent=2)
			except Exception as e:
				print("[warn] test evaluation skipped:", e)

		print("Done. Outputs saved to:", args.outputs)
	else:
		if not args.image:
			raise SystemExit("--image path is required in predict mode")
		artifacts_dir = os.path.join(args.outputs, "artifacts")
		classes_path = os.path.join(artifacts_dir, "classes.json")
		best_path = os.path.join(artifacts_dir, "best.pt")
		stats_path = os.path.join(artifacts_dir, "class_color_stats.json")
		if not (os.path.exists(best_path) and os.path.exists(classes_path) and os.path.exists(stats_path)):
			raise SystemExit("Model artifacts not found. Run in train mode first.")
		classes = json.load(open(classes_path))["classes"]
		device = "cuda" if torch.cuda.is_available() else "cpu"
		ckpt = torch.load(best_path, map_location=device)
		model = build_model(num_classes=len(classes), model_name=ckpt.get("model", "small"), pretrained=False).to(device)
		model.load_state_dict(ckpt["state_dict"])
		model.eval()
		img = cv2.imread(args.image, cv2.IMREAD_COLOR)
		if img is None:
			raise SystemExit(f"Failed to read {args.image}")
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		img = cv2.resize(img, (args.image_size, args.image_size), interpolation=cv2.INTER_AREA)
		arr = img.astype(np.float32) / 255.0
		mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
		std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
		arr = (arr - mean) / std
		arr = np.transpose(arr, (2, 0, 1))
		x = torch.from_numpy(arr).unsqueeze(0).to(device)
		with torch.no_grad():
			logits = model(x)
			pred_idx = int(torch.argmax(logits, dim=1).cpu().item())
		pred_class = classes[pred_idx]
		stats = json.load(open(stats_path))
		recs = data_driven_recommendation(args.image, pred_class, stats)
		print(json.dumps({
		"predicted_class": pred_class, 
		"recommendations": {
			"pesticide_type": recs["pesticide_type"],
			"pesticide_amount": recs["pesticide_amount"],
			"fertilizer_type": recs["fertilizer_type"],
			"fertilizer_amount": recs["fertilizer_amount"],
			"water_amount": recs["water_amount"]
		}
	}, indent=2))


if __name__ == "__main__":
	main()
 

