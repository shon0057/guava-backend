from contextlib import asynccontextmanager
from datetime import datetime
import gc
import glob
import json
import os
import uuid
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
from sklearn.cluster import KMeans
import torch
from ultralytics import YOLO

# 1. 解決 Render 系統目錄唯讀警告
os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"

MODEL_PATH = "best.pt"
CONFIG_PATH = "model_config.json"
GUAVA_PIPELINE_PATH = "guava_kmeans_pipeline.pkl"
WATERMELON_PIPELINE_PATH = "watermelon_kmeans_pipeline_V2.pkl"
UPLOAD_DIR = "static/uploads"
BASE_URL = "https://guava-backend-ekg3.onrender.com"
os.makedirs(UPLOAD_DIR, exist_ok=True)

yolo_model = None
model_config = {}
guava_pipeline = None
watermelon_pipeline = None


# 輔助函式：延遲載入 YOLO 模型（避免 Render 啟動時 Port 綁定超時）
def get_yolo_model():
  global yolo_model
  if yolo_model is None and os.path.exists(MODEL_PATH):
    print("⏳ 正在載入 YOLO 多果種模型...")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to("cpu")
    print(f"✅ YOLO 多果種模型成功載入！支援類別: {yolo_model.names}")
  return yolo_model


# 輔助函式：自動清理舊圖片，只保留最近 N 張
def cleanup_old_images(max_keep: int = 20):
  try:
    files = glob.glob(os.path.join(UPLOAD_DIR, "fruit_*.jpg"))
    if len(files) > max_keep:
      files.sort(key=os.path.getmtime)
      for old_file in files[:-max_keep]:
        os.remove(old_file)
  except Exception as e:
    print(f"⚠️ 清理舊圖時發生警告: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
  global model_config, guava_pipeline, watermelon_pipeline

  # 全域強制極簡模式：關閉梯度追蹤與單執行緒，降低模型記憶體腳印
  torch.set_grad_enabled(False)
  torch.set_num_threads(1)

  if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
      model_config = json.load(f)
    print(
        f"✅ 設定檔載入成功 (版本: {model_config.get('version', 'Unknown')})"
    )
  else:
    model_config = {
        "version": "3.1.0-clahe-weighted-ml",
        "guava": {"threshold_1_to_2": 28.01, "threshold_2_to_3": 22.51},
        "watermelon": {"score_1_to_2": 13.5, "score_2_to_3": 9.5},
    }

  # 載入芭樂 6 維非監督式管線
  if os.path.exists(GUAVA_PIPELINE_PATH):
    try:
      guava_pipeline = joblib.load(GUAVA_PIPELINE_PATH)
      print(
          f"✅ 芭樂 6D K-Means 模型載入成功 (Silhouette:"
          f" {guava_pipeline.get('silhouette_score', 'N/A')})"
      )
    except Exception as e:
      print(f"⚠️ 芭樂 .pkl 載入失敗，將啟用門檻備援模式: {e}")

  # 載入小玉西瓜 4 維非監督式管線 (V2 CLAHE 去陰影版)
  if os.path.exists(WATERMELON_PIPELINE_PATH):
    try:
      watermelon_pipeline = joblib.load(WATERMELON_PIPELINE_PATH)
      print(
          f"✅ 小玉西瓜 4D K-Means 模型載入成功 (Silhouette:"
          f" {watermelon_pipeline.get('silhouette_score', 'N/A')})"
      )
    except Exception as e:
      print(f"⚠️ 小玉西瓜 .pkl 載入失敗，將啟用門檻備援模式: {e}")

  yield
  print("🛑 伺服器關閉")


app = FastAPI(
    title="Multi-Fruit AI Quality Assessment API",
    description="芭樂與小玉西瓜多維度非監督式品質分級後端服務",
    version="3.1.0-clahe-weighted-ml",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 演算法模組 A：芭樂質地與色澤分析 (動態內縮 20% ROI + CLAHE + 加權 6D K-Means)
# ==========================================
def analyze_guava(
    img_work: np.ndarray,
    annotated_img: np.ndarray,
    box_coords: tuple,
    cfg: dict,
) -> dict:
  h, w = img_work.shape[:2]
  x1, y1, x2, y2 = box_coords
  box_w, box_h = x2 - x1, y2 - y1

  # 1. 依 YOLO 框寬高動態內縮 20%，與訓練管線 100% 對齊
  pad_x, pad_y = int(box_w * 0.20), int(box_h * 0.20)
  xmin, ymin = max(0, x1 + pad_x), max(0, y1 + pad_y)
  xmax, ymax = min(w, x2 - pad_x), min(h, y2 - pad_y)

  if xmax <= xmin or ymax <= ymin:
    xmin, ymin, xmax, ymax = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

  # 畫出紅色分析區域框
  cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)

  crop_img = img_work[ymin:ymax, xmin:xmax].copy()
  crop_img = cv2.resize(crop_img, (250, 250), interpolation=cv2.INTER_AREA)

  # 2. 萃取 6 維物理與色彩特徵（加入 CLAHE 凸顯室內柔光下之顆粒陰影）
  gray_raw = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  gray = clahe.apply(gray_raw)

  fruit_mask = gray_raw > 15
  if np.sum(fruit_mask) == 0:
    fruit_mask = np.ones_like(gray, dtype=bool)

  texture_std = float(np.std(gray[fruit_mask]))
  laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F)[fruit_mask].var())
  edges = cv2.Canny(gray, 50, 150)
  edge_density = float(
      np.sum(edges[fruit_mask] > 0) / np.sum(fruit_mask) * 100.0
  )

  hsv = cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV)
  lab = cv2.cvtColor(crop_img, cv2.COLOR_BGR2Lab)
  hsv_h_mean = float(np.mean(hsv[:, :, 0][fruit_mask]))
  hsv_s_mean = float(np.mean(hsv[:, :, 1][fruit_mask]))
  lab_a_mean = float(np.mean(lab[:, :, 1][fruit_mask]))

  del crop_img, gray_raw, gray, fruit_mask, edges, hsv, lab
  gc.collect()

  # 3. 優先使用 6 維加權非監督式 K-Means 管線推論
  if guava_pipeline is not None:
    features = np.array([[
        texture_std,
        laplacian_var,
        edge_density,
        hsv_h_mean,
        hsv_s_mean,
        lab_a_mean,
    ]])
    features_scaled = guava_pipeline["scaler"].transform(features)
    weights = guava_pipeline.get(
        "feature_weights", np.array([1.8, 1.8, 1.8, 0.8, 0.8, 0.8])
    )
    features_weighted = features_scaled * weights
    raw_cluster = int(guava_pipeline["kmeans"].predict(features_weighted)[0])
    group = int(guava_pipeline["cluster_to_group"][raw_cluster])
    score = round(laplacian_var, 2)
  else:
    # 防呆備援：若無 .pkl 則退回傳統單維度門檻
    t12 = cfg.get("threshold_1_to_2", 28.01)
    t23 = cfg.get("threshold_2_to_3", 22.51)
    score = round(texture_std, 2)
    if texture_std >= t12:
      group = 1
    elif texture_std >= t23:
      group = 2
    else:
      group = 3

  # 4. 整體品質與農業特徵對應說明
  if group == 1:
    quality, desc = (
        "Excellent",
        "果皮顆粒凹凸立體且色澤柔和翠綠 (特級脆口品質)",
    )
  elif group == 2:
    quality, desc = (
        "Good",
        "果皮微轉熟黃且紋理適中 (熟成風味品質)",
    )
  else:
    quality, desc = (
        "Standard",
        "果皮表面較平滑且色澤偏深青綠 (標準清爽品質)",
    )

  return {
      "fruit_type": "guava",
      "fruit_name_zh": "芭樂",
      "score": score,
      "group": group,
      "quality": quality,
      "description": desc,
      "metrics": {
          "texture_std": round(texture_std, 2),
          "laplacian_var": round(laplacian_var, 2),
          "edge_density": round(edge_density, 2),
          "hsv_h_mean": round(hsv_h_mean, 2),
          "hsv_s_mean": round(hsv_s_mean, 2),
          "lab_a_mean": round(lab_a_mean, 2),
      },
  }


# ==========================================
# 演算法模組 B：小玉西瓜紋路與熟度分析 (動態內縮 15% ROI + CLAHE + 4D 非監督式 K-Means)
# ==========================================
def analyze_watermelon(
    img_work: np.ndarray,
    annotated_img: np.ndarray,
    box_coords: tuple,
    cfg: dict,
) -> dict:
  h, w = img_work.shape[:2]
  x1, y1, x2, y2 = box_coords
  box_w, box_h = x2 - x1, y2 - y1

  # 1. 動態內縮 15% 作為 ROI，避開圓弧邊緣背景與反光
  pad_x, pad_y = int(box_w * 0.15), int(box_h * 0.15)
  xmin, ymin = max(0, x1 + pad_x), max(0, y1 + pad_y)
  xmax, ymax = min(w, x2 - pad_x), min(h, y2 - pad_y)

  if xmax <= xmin or ymax <= ymin:
    xmin, ymin, xmax, ymax = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

  # 畫出藍色分析區域框
  cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), (255, 180, 0), 2)

  roi_raw = img_work[ymin:ymax, xmin:xmax].copy()
  roi_h, roi_w = roi_raw.shape[:2]

  # 統一縮放至 250x250，與訓練管線 V2 尺度 100% 一致
  crop_img = cv2.resize(roi_raw, (250, 250), interpolation=cv2.INTER_AREA)
  del roi_raw

  # 2. 轉換至 Lab 色彩空間並套用 CLAHE 消除局部拍攝陰影
  lab = cv2.cvtColor(crop_img, cv2.COLOR_BGR2Lab)
  del crop_img
  l_raw, a_chan, b_chan = cv2.split(lab)

  clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
  l_eq = clahe.apply(l_raw)
  lab_eq = cv2.merge([l_eq, a_chan, b_chan])

  # 使用像素級 K-Means (K=2) 分離「深色黑紋」與「淺綠底色」
  pixels = lab_eq.reshape((-1, 3)).astype(np.float32)
  km_pixel = KMeans(n_clusters=2, n_init=5, random_state=42)
  labels = km_pixel.fit_predict(pixels)
  centers = km_pixel.cluster_centers_

  dark_cluster = int(np.argmin(centers[:, 0]))
  light_cluster = 1 - dark_cluster

  stripe_mask = (labels == dark_cluster).reshape(250, 250).astype(np.uint8)
  base_mask = labels == light_cluster

  # 3. 萃取 4 維物理與成熟度特徵
  dist_transform = cv2.distanceTransform(stripe_mask, cv2.DIST_L2, 5)
  stripe_pixels = dist_transform[stripe_mask > 0]
  stripe_width_px = (
      float(np.mean(stripe_pixels) * 2.0) if len(stripe_pixels) > 0 else 0.0
  )

  stripe_ratio_pct = float(np.sum(stripe_mask) / (250 * 250) * 100.0)

  l_flat = l_raw.flatten()
  if np.sum(base_mask) > 0 and np.sum(labels == dark_cluster) > 0:
    contrast_diff = float(
        np.mean(l_flat[base_mask]) - np.mean(l_flat[labels == dark_cluster])
    )
  else:
    contrast_diff = 0.0

  b_flat = b_chan.flatten()
  lab_b_mean = (
      float(np.mean(b_flat[base_mask]))
      if np.sum(base_mask) > 0
      else float(np.mean(b_flat))
  )

  # 4. 視覺化：把抓出的黑紋輪廓描繪在回傳圖片上 (黃色細線)
  mask_vis = (stripe_mask * 255).astype(np.uint8)
  mask_restored = cv2.resize(
      mask_vis, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST
  )
  contours, _ = cv2.findContours(
      mask_restored, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  cv2.drawContours(
      annotated_img[ymin:ymax, xmin:xmax], contours, -1, (0, 255, 255), 1
  )

  del (
      lab,
      l_raw,
      a_chan,
      b_chan,
      l_eq,
      lab_eq,
      pixels,
      labels,
      stripe_mask,
      dist_transform,
      mask_vis,
      mask_restored,
  )
  gc.collect()

  # 5. 優先使用 4 維非監督式 K-Means 管線推論整體品質
  if watermelon_pipeline is not None:
    features = np.array(
        [[stripe_width_px, stripe_ratio_pct, contrast_diff, lab_b_mean]]
    )
    features_scaled = watermelon_pipeline["scaler"].transform(features)
    raw_cluster = int(watermelon_pipeline["kmeans"].predict(features_scaled)[0])
    group = int(watermelon_pipeline["cluster_to_group"][raw_cluster])
  else:
    # 防呆備援：若無 .pkl 則退回傳統單維度門檻
    t12 = cfg.get("score_1_to_2", 13.5)
    t23 = cfg.get("score_2_to_3", 9.5)
    if stripe_width_px >= t12:
      group = 1
    elif stripe_width_px >= t23:
      group = 2
    else:
      group = 3

  # 6. 整體品質與紋路特徵對應說明
  if group == 1:
    quality, desc = (
        "Premium",
        f"黑紋粗大飽滿且分佈密集 (均寬 {stripe_width_px:.1f}px)，整體外觀品質特優",
    )
  elif group == 2:
    quality, desc = (
        "Fine",
        f"黑紋清晰且底色轉黃熟成度佳 (均寬 {stripe_width_px:.1f}px)，整體外觀品質優良",
    )
  else:
    quality, desc = (
        "Standard",
        f"黑紋較細淺且對比度較平緩 (均寬 {stripe_width_px:.1f}px)，整體外觀品質標準",
    )

  return {
      "fruit_type": "watermelon",
      "fruit_name_zh": "小玉西瓜",
      "score": round(stripe_width_px, 2),
      "group": group,
      "quality": quality,
      "description": desc,
      "metrics": {
          "stripe_width_px": round(stripe_width_px, 2),
          "stripe_ratio_pct": round(stripe_ratio_pct, 2),
          "contrast_diff": round(contrast_diff, 2),
          "lab_b_mean": round(lab_b_mean, 2),
      },
  }


@app.post("/api/v1/classify")
async def classify_fruit(file: UploadFile = File(...)):
  model = get_yolo_model()
  if model is None:
    raise HTTPException(status_code=500, detail="模型未就緒，找不到 best.pt")

  try:
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_raw = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    del contents, nparr
    gc.collect()
    if img_raw is None:
      raise HTTPException(status_code=400, detail="無效的圖片檔案")

    # 折衷安全解析度（最大寬度 1024px）＋ INTER_AREA 保留顆粒細節，並立即釋放原圖
    h_raw, w_raw = img_raw.shape[:2]
    work_w = min(w_raw, 1024)
    work_h = int(h_raw * (work_w / w_raw))

    img_work = cv2.resize(
        img_raw, (work_w, work_h), interpolation=cv2.INTER_AREA
    )
    del img_raw
    gc.collect()

    h, w, _ = img_work.shape

    # YOLO 推論（內部自動處理 640 縮放，回傳座標對應 1024px 的 img_work）
    with torch.inference_mode():
      results = model.predict(
          source=img_work,
          imgsz=640,
          conf=0.45,
          max_det=1,
          verbose=False,
          save=False,
          show=False,
      )

    detected = False
    annotated_img = img_work.copy()
    analysis_res = None

    if len(results) > 0 and len(results[0].boxes) > 0:
      box = results[0].boxes[0]
      x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
      conf = float(box.conf[0])
      cls_id = int(box.cls[0])
      fruit_type = model.names[cls_id].lower()
      detected = True

      # 依果種繪製外框 (芭樂綠框、西瓜橘紅框)
      box_color = (0, 255, 0) if "guava" in fruit_type else (0, 100, 255)
      cv2.rectangle(annotated_img, (x1, y1), (x2, y2), box_color, 3)
      cv2.putText(
          annotated_img,
          f"{fruit_type.upper()} {conf:.2f}",
          (x1, max(25, y1 - 10)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.9,
          box_color,
          2,
      )

      # 自動分流至對應演算法
      if "watermelon" in fruit_type:
        analysis_res = analyze_watermelon(
            img_work,
            annotated_img,
            (x1, y1, x2, y2),
            model_config.get("watermelon", {}),
        )
      else:
        analysis_res = analyze_guava(
            img_work,
            annotated_img,
            (x1, y1, x2, y2),
            model_config.get("guava", {}),
        )

    del results
    gc.collect()

    # 若未偵測到任何水果的防呆機制
    if not detected:
      cv2.putText(
          annotated_img,
          "NO FRUIT DETECTED (Fallback Center)",
          (20, 40),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.85,
          (0, 0, 255),
          2,
      )
      fallback_box = (
          max(0, w // 2 - 150),
          max(0, h // 2 - 150),
          min(w, w // 2 + 150),
          min(h, h // 2 + 150),
      )
      analysis_res = analyze_guava(
          img_work,
          annotated_img,
          fallback_box,
          model_config.get("guava", {}),
      )
      analysis_res["fruit_type"] = "unknown"
      analysis_res["fruit_name_zh"] = "未偵測到目標"

    # 存檔回傳前縮回 640px 寬度，加速手機端載入圖片並節省硬碟空間
    if w > 640:
      out_h = int(h * (640.0 / w))
      output_img = cv2.resize(
          annotated_img, (640, out_h), interpolation=cv2.INTER_AREA
      )
    else:
      output_img = annotated_img

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:8]
    save_filename = f"fruit_{timestamp}_{unique_id}.jpg"
    save_path = os.path.join(UPLOAD_DIR, save_filename)
    cv2.imwrite(save_path, output_img)

    # 順便覆蓋存一份固定除錯圖
    cv2.imwrite(os.path.join(UPLOAD_DIR, "latest_guava.jpg"), output_img)

    cleanup_old_images(max_keep=20)
    del img_work, annotated_img, output_img
    gc.collect()

    image_public_url = f"{BASE_URL}/static/uploads/{save_filename}"
    print(
        f"\n📸 [Processed] Type: {analysis_res['fruit_type']} | Score:"
        f" {analysis_res['score']} | Group: {analysis_res['group']}"
    )
    print(f"🔗 View marked image at: {image_public_url}\n")

    return {
        "status": "success",
        "data": {
            "filename": file.filename,
            "fruit_type": analysis_res["fruit_type"],
            "fruit_name_zh": analysis_res["fruit_name_zh"],
            "score": analysis_res["score"],
            "group": analysis_res["group"],
            "quality": analysis_res["quality"],
            "description": analysis_res["description"],
            "metrics": analysis_res["metrics"],
            "yolo_detected": detected,
            "image_url": image_public_url,
            "version": model_config.get("version", "Unknown"),
        },
    }

  except Exception as e:
    gc.collect()
    raise HTTPException(status_code=500, detail=f"伺服器處理失敗: {str(e)}")


@app.get("/")
def health_check():
  return {
      "status": "online",
      "message": "芭樂 & 小玉西瓜雙果種 AI 整體品質分級後端服務運作中",
      "model_file_exists": os.path.exists(MODEL_PATH),
      "guava_pkl_loaded": guava_pipeline is not None,
      "watermelon_pkl_loaded": watermelon_pipeline is not None,
      "model_loaded": yolo_model is not None,
      "current_config_version": model_config.get("version", "Unknown"),
  }
