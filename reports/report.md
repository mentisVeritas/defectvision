# DefectVision — Полный технический отчёт  
## Unit 15: Fundamentals of Artificial Intelligence (AI) and Intelligent Systems  
### Manufacturing Defect Detection using a Custom CNN Architecture

| Поле | Значение |
|------|----------|
| **Проект** | DefectVision |
| **Путь** | `/Users/user/PycharmProjects/Learning/AI/projects/defectvision` |
| **Unit code** | K/618/5660 (Pearson BTEC HN) |
| **Дата отчёта** | 1 июня 2026 |
| **Статус** | Рабочий прототип: обученные модели, CLI, Streamlit (3 вкладки), evaluation pipeline |

---

## Важное уточнение по заданию

В названии задания указано **«Custom CNN Architecture»** в контексте **Manufacturing Defect Detection**. В проекте реализованы **две собственные CNN-архитектуры** (без pretrained VGG/ResNet):

1. **Convolutional Autoencoder (Conv AE)** — production-модель, unsupervised anomaly detection.
2. **U-Net Autoencoder (U-Net AE)** — экспериментальная custom CNN с skip-connections.

**Задача:** не многоклассовая классификация 8 типов дефектов, а **бинарная детекция** (GOOD / DEFECT) через **ошибку реконструкции** + **heatmap локализации**. Обучение — **только на нормальных (good) изображениях**; метки дефектов используются только на этапе evaluation.

Это соответствует реальному промышленному сценарию, когда размеченных дефектов мало или их нет, но нужно контролировать качество продукции.

---

# 1. Dataset

## 1.1 Какой датасет используется

**MVTec Anomaly Detection (MVTec AD)** — стандартный промышленный бенчмарк для visual anomaly detection / defect detection.

В проекте зафиксирована **единственная категория: `cable`** (кабельная продукция).

## 1.2 Источник датасета

| Параметр | Значение |
|----------|----------|
| Название | MVTec AD — Cable |
| URL | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| Тип | Промышленные RGB-изображения с пиксельными масками (маски в проекте **не используются**) |
| Лицензия | Research / academic (согласно условиям MVTec) |
| Локальное размещение | `data/raw/cable/` |

## 1.3 Количество изображений

### Исходные данные (raw)

| Раздел | Путь | Количество |
|--------|------|------------|
| Train (только good) | `data/raw/cable/train/good/` | **224** |

### Обработанные данные (processed) — используются в pipeline

| Раздел | Путь | Количество | Примечание |
|--------|------|------------|------------|
| Train good | `data/processed/cable/train/good/` | **190** | 85% от 224 |
| Val good | `data/processed/cable/val/good/` | **34** | 15% от 224 |
| Test good | `data/processed/cable/test/good/` | **58** | из MVTec test |
| Test defects (все типы) | `data/processed/cable/test/<defect>/` | **92** | из MVTec test |
| **Test total** | | **150** | |
| **Всего processed** | train + val + test | **374** | |

**Обучение:** только **190 good-изображений**. Дефектные изображения в train **не участвуют**.

## 1.4 Количество классов

| Контекст | Количество классов | Описание |
|----------|-------------------|----------|
| **Обучение** | **1** | `good` (норма) |
| **Evaluation (test)** | **9 категорий** | 1 good + 8 типов дефектов MVTec |
| **Бинарная метка** | **2** | `0` = good, `1` = defect (любой тип) |

## 1.5 Названия классов

**Train / Val:**  
- `good`

**Test (все категории):**
1. `good`
2. `bent_wire`
3. `cable_swap`
4. `combined`
5. `cut_inner_insulation`
6. `cut_outer_insulation`
7. `missing_cable`
8. `missing_wire`
9. `poke_insulation`

## 1.6 Распределение изображений по классам

### Train / Val (только good)

| Split | Количество | Доля |
|-------|------------|------|
| train/good | 190 | 84.8% от 224 raw |
| val/good | 34 | 15.2% от 224 raw |

### Test set (полное распределение)

| Класс | Изображений | Доля от test (%) |
|-------|-------------|------------------|
| good | 58 | 38.7% |
| bent_wire | 13 | 8.7% |
| cable_swap | 12 | 8.0% |
| combined | 11 | 7.3% |
| cut_inner_insulation | 14 | 9.3% |
| cut_outer_insulation | 10 | 6.7% |
| missing_cable | 12 | 8.0% |
| missing_wire | 10 | 6.7% |
| poke_insulation | 10 | 6.7% |
| **Итого defects** | **92** | **61.3%** |
| **Итого test** | **150** | **100%** |

Дисбаланс: на test дефектов больше, чем good (61% vs 39%). На train дисбаланса по типам дефектов нет — дефекты не используются.

## 1.7 Структура папок

```
defectvision/
├── data/
│   ├── raw/
│   │   └── cable/
│   │       ├── train/
│   │       │   └── good/              # 224 PNG
│   │       └── test/
│   │           ├── good/              # 58
│   │           ├── bent_wire/         # 13
│   │           ├── cable_swap/        # 12
│   │           ├── combined/          # 11
│   │           ├── cut_inner_insulation/  # 14
│   │           ├── cut_outer_insulation/  # 10
│   │           ├── missing_cable/     # 12
│   │           ├── missing_wire/      # 10
│   │           └── poke_insulation/   # 10
│   ├── processed/
│   │   └── cable/
│   │       ├── train/good/            # 190
│   │       ├── val/good/              # 34
│   │       └── test/                  # зеркало raw/test (150)
│   └── README.md
├── models/
│   ├── conv_ae_best.pth               # production checkpoint
│   ├── unet_best.pth                  # experimental checkpoint
│   ├── threshold.json                 # сохранённый порог production
│   └── checkpoints/
│       └── last.pth                   # resume training
├── src/                               # ML core library
├── scripts/                           # CLI: prepare, train, evaluate, predict
├── app/                               # Streamlit deployment
├── notebooks/                         # experiments & evaluation
├── assets/results/                    # графики, error galleries
├── reports/
│   ├── summary.md                     # авто-отчёт evaluate.py
│   └── report.md                      # этот документ
└── config.yaml                        # единый конфиг
```

**Скрипт подготовки:** `python scripts/prepare_data.py`  
**Логика:** shuffle 224 good → split 85%/15% → копирование test из raw без изменений.

## 1.8 Preprocessing (все этапы)

Реализовано в `src/augmentation.py`, `scripts/prepare_data.py`.

| # | Этап | Train | Val / Test | Реализация |
|---|------|-------|------------|------------|
| 1 | Сбор путей | ✅ | ✅ | `src/dataset.py`, `prepare_data.py` |
| 2 | Загрузка изображения | ✅ | ✅ | PIL `Image.open().convert("RGB")` |
| 3 | Resize | ✅ | ✅ | **256×256**, bilinear (`InterpolationMode.BILINEAR`) |
| 4 | Augmentation | ✅ | ❌ | см. §1.9 |
| 5 | ToTensor | ✅ | ✅ | float32, диапазон **[0, 1]** |
| 6 | ImageNet normalization | ❌ | ❌ | Намеренно не используется |
| 7 | Grayscale / CLAHE | ❌ | ❌ | Не реализовано |
| 8 | Pixel masks MVTec | ❌ | ❌ | Не используются |

**Причины выбора preprocessing:**
- Decoder с **Sigmoid** → целевой диапазон пикселей [0, 1].
- Единообразие train / val / test / inference (Streamlit, CLI).
- MSE loss по пикселям в [0, 1] без конфликта нормализации.

## 1.9 Data Augmentation (все этапы)

Из `config.yaml` + `src/augmentation.py`. Применяется **только к train/good**.

| Аугментация | Параметр в config | Значение | Статус |
|-------------|-------------------|----------|--------|
| `RandomHorizontalFlip` | `horizontal_flip` | `true`, p=0.5 | ✅ |
| `RandomVerticalFlip` | `vertical_flip` | `false` | ❌ отключено |
| `RandomRotation` | `rotation` | **±3°** | ✅ |
| `ColorJitter` brightness | `brightness` | **0.05** | ✅ |
| `ColorJitter` contrast | `contrast` | **0.05** | ✅ |

**Не используется:**
- Gaussian noise, elastic transform, cutout, mixup
- Сильный поворот (>3°)
- Vertical flip (ориентация кабеля важна)

**Обоснование:** кабель имеет структурную анизотропию (провода, изоляция); сильные геометрические искажения могут ухудшить обучение «нормального» паттерна.

---

# 2. CNN Architecture

В проекте две **custom CNN-архитектуры**, реализованные с нуля в `src/model.py` (без pretrained weights).

---

## 2.1 Production: Convolutional Autoencoder (`conv_ae`)

**Класс:** `ConvolutionalAutoencoder`  
**Checkpoint:** `models/conv_ae_best.pth`  
**Параметры:** **34,699,939** trainable  
**Вход:** 256 × 256 × 3 (RGB)  
**Выход:** 256 × 256 × 3 (реконструкция)

### Encoder — слой за слоем

| Блок | Слои | Выход (H×W×C) при input 256 |
|------|------|------------------------------|
| **enc1** | Conv2d(3→32, k=3, pad=1) → BatchNorm2d(32) → LeakyReLU(0.2) → MaxPool2d(2) | 128×128×32 |
| **enc2** | Conv2d(32→64, k=3, pad=1) → BN → LeakyReLU(0.2) → MaxPool2d(2) | 64×64×64 |
| **enc3** | Conv2d(64→128, k=3, pad=1) → BN → LeakyReLU(0.2) → MaxPool2d(2) | 32×32×128 |
| **enc4** | Conv2d(128→256, k=3, pad=1) → BN → LeakyReLU(0.2) → MaxPool2d(2) | **16×16×256** |
| **FC encode** | Flatten → Linear(**65536 → 256**) | latent **z ∈ ℝ²⁵⁶** |

`flatten_dim` = 256 × 16 × 16 = **65,536**

### Bottleneck (полносвязный)

| Слой | Описание |
|------|----------|
| `fc_encode` | 65536 → 256 (сжатие ~256×) |
| `fc_decode` | 256 → 65536 (развёртка) |

### Decoder — слой за слоем

| Блок | Слои | Выход |
|------|------|-------|
| Reshape | view(256, 16, 16) | 16×16×256 |
| **dec1** | ConvTranspose2d(256→128, k=4, s=2, pad=1) → BN → ReLU | 32×32×128 |
| **dec2** | ConvTranspose2d(128→64, k=4, s=2, pad=1) → BN → ReLU | 64×64×64 |
| **dec3** | ConvTranspose2d(64→32, k=4, s=2, pad=1) → BN → ReLU | 128×128×32 |
| **dec4** | ConvTranspose2d(32→3, k=4, s=2, pad=1) → **Sigmoid** | **256×256×3** |

### Размер входного изображения

**256 × 256 × 3** (задаётся `config.yaml` → `data.img_size: 256`).  
Требование: `img_size` делится на 16 (4 стадии pooling).

### Количество параметров

**34,699,939** (Conv AE production)

### Функции активации

| Зона | Активация |
|------|-----------|
| Encoder (скрытые) | LeakyReLU(negative_slope=0.2) |
| Decoder (скрытые) | ReLU |
| Выход decoder | Sigmoid → [0, 1] |

### Pooling-слои

| Тип | Где | Эффект |
|-----|-----|--------|
| MaxPool2d(2) | enc1–enc4 | Downsample ×2 на каждом блоке → **×16** суммарно |
| ConvTranspose2d stride=2 | dec1–dec4 | Upsample ×2 на каждом блоке → восстановление 256×256 |

### Regularization

| Метод | Параметр | Статус |
|-------|----------|--------|
| BatchNorm2d | После Conv в encoder/decoder | ✅ |
| Early stopping | patience = 25 по val MSE | ✅ |
| ReduceLROnPlateau | factor=0.5, patience=8, min_lr=1e-6 | ✅ |
| Gradient clipping | max_norm = 1.0 | ✅ |
| Data augmentation | train only | ✅ |
| Dropout | — | ❌ не используется |
| Weight decay (L2) | — | ❌ явно не задан |

### Anomaly scoring (inference, не часть CNN)

| Параметр | Значение |
|----------|----------|
| Метод | `topk` — среднее по **20%** пикселей с max \|original − reconstructed\| |
| Порог production | **0.157750** (90-й перцентиль scores на val/good) |
| Источник порога | `models/threshold.json` |

### Причины архитектурных решений

| Решение | Причина |
|---------|---------|
| Autoencoder вместо классификатора | Unsupervised AD: обучение без меток дефектов |
| 4 уровня pooling | Баланс receptive field и детализации для 256×256 |
| FC bottleneck latent_dim=256 | Компактное представление «нормы»; экспериментально лучше, чем 512 |
| LeakyReLU в encoder | Меньше «мёртвых» нейронов |
| Sigmoid output | Согласованность с ToTensor [0,1] |
| topk 20% scoring | Локальные дефекты не размываются средним по всему кадру |
| Custom from scratch | Требование задания: собственная CNN без pretrained |

### Отличия от популярных моделей (VGG, ResNet и др.)

| Аспект | DefectVision Conv AE | VGG / ResNet (классификация) |
|--------|----------------------|------------------------------|
| Задача | Реконструкция + anomaly score | Классификация по классам |
| Pretrained | **Нет** | Обычно ImageNet weights |
| Выход | Изображение 256×256 | Logits (N классов) |
| Обучение | Только good images | Supervised, все классы |
| Локализация | Heatmap pixel error | Grad-CAM (не реализован) |
| Skip connections | Нет (в Conv AE) | ResNet — residual blocks |
| Параметры | ~34.7M | ResNet18 ~11M (но pretrained) |

---

## 2.2 Experimental: U-Net Autoencoder (`unet`)

**Класс:** `UnetAutoencoder`  
**Checkpoint:** `models/unet_best.pth`  
**Параметры:** **4,615,235** trainable  
**Статус:** обучена, но **не production** (хуже Conv AE на test)

### Архитектура — слой за слоем

| Компонент | Описание | Каналы |
|-----------|----------|--------|
| **inc** | DoubleConv(3→32): 2×(Conv3×3→BN→LeakyReLU) | 32, 256×256 |
| **down1** | DownBlock: DoubleConv → MaxPool | 64, 128×128 (+ skip 64@256) |
| **down2** | DownBlock | 128, 64×64 (+ skip) |
| **down3** | DownBlock | 256, 32×32 (+ skip) |
| **down4** | DownBlock | 256, 16×16 (+ skip) |
| **bottleneck** | DoubleConv(256→256) | 256, 16×16 |
| **up1** | UpBlock: ConvTranspose2d + concat skip + DoubleConv | 128 |
| **up2** | UpBlock | 64 |
| **up3** | UpBlock | 32 |
| **up4** | UpBlock | 32 |
| **outc** | Conv2d(32→3, 1×1) → Sigmoid | 3, 256×256 |

**Особенность:** skip connections сохраняют fine-grained detail для мелких дефектов (теоретическое преимущество над FC bottleneck Conv AE).

---

# 3. Training

## 3.1 Framework и стек

| Компонент | Версия / значение |
|-----------|-------------------|
| **Framework** | PyTorch 2.x |
| Vision | torchvision |
| Metrics | scikit-learn |
| Progress | tqdm (`src/progress.py`) |
| UI | Streamlit 1.x |
| Config | YAML (`config.yaml`) |
| Python | 3.11 |
| Notebooks | Jupyter (`01_experiments.ipynb`, `02_evaluation.ipynb`) |

## 3.2 Гиперпараметры (production Conv AE)

| Параметр | Значение |
|----------|----------|
| **Optimizer** | Adam |
| **Loss function** | CombinedReconstructionLoss: **MSE** (weight 1.0) + optional **(1−SSIM)** (weight 0.1 в config) |
| **Learning rate (initial)** | **1×10⁻⁴** |
| **Batch size** | **16** |
| **Epochs (max)** | **150** |
| **Best epoch (Conv AE)** | **112** |
| **Best val loss (MSE)** | **0.007457** |
| **LR Scheduler** | ReduceLROnPlateau (enabled): factor=0.5, patience=8, min_lr=1e-6 |
| **Early stopping** | patience=**25** по validation MSE |
| **Gradient clipping** | max_norm=**1.0** |
| **Device** | **auto** → **MPS (Apple Metal)** на Mac Apple Silicon |
| **Resume** | `true` — `models/checkpoints/last.pth` |

## 3.3 Train / Validation Accuracy

**Не применимо и не реализовано.**

Модель **unsupervised**: метрика обучения — **reconstruction MSE loss**, не classification accuracy.

| Метрика | Значение |
|---------|----------|
| Train Accuracy | **N/A** |
| Validation Accuracy | **N/A** |
| Best validation loss (Conv AE) | **0.007457** (epoch 112) |
| Best validation loss (U-Net) | **0.000494** (epoch 115) |

## 3.4 Время обучения

**Формально не залогировано** в репозитории (training logs удалены при cleanup).

| Оценка | Значение |
|--------|----------|
| Conv AE | ~112 эпох, 190 train images, batch 16 ≈ 12 batch/epoch, MPS |
| Примерная длительность | **1.5–3 часа** на Apple Silicon (оценочно) |
| U-Net | ~115 эпох, аналогичный порядок |

**Рекомендация:** зафиксировать `time python scripts/train.py` при следующем запуске для отчёта.

## 3.5 Используемое оборудование

| Параметр | Значение |
|----------|----------|
| Устройство | **MPS (Apple Metal Performance Shaders)** |
| Приоритет `device: auto` | CUDA → MPS → CPU |
| Реализация | `src/utils.py::get_device()` |
| Конкретная модель Mac | Не задокументирована в проекте |
| CUDA | Не использовалась на текущей машине |

## 3.6 Команды обучения

```bash
python scripts/prepare_data.py
python scripts/train.py
python scripts/train.py --resume
python scripts/train.py --epochs 50
```

---

# 4. Results

Все метрики ниже — **test set** (150 изображений), порог **val/good p90**, scoring **topk 20%**, если не указано иное.

## 4.1 Сводная таблица метрик (Conv AE — production)

| Метрика | Значение |
|---------|----------|
| **Train Accuracy** | **N/A** (unsupervised) |
| **Validation Accuracy** | **N/A** (unsupervised) |
| **Test Accuracy** | **0.7000 (70.0%)** |
| **Precision** | **0.9434** |
| **Recall** | **0.5435** |
| **F1-score** | **0.6897** |
| **AUC-ROC** | **0.8199** |

**Порог:** 0.157750 (`val/good p90`)  
**False positives на good:** 3/58 (FPR 5.2%)

## 4.2 Confusion Matrix (Conv AE, binary)

```
                    Predicted
                    GOOD    DEFECT
Actual GOOD          55       3       (TN=55, FP=3)
Actual DEFECT        42      50       (FN=42, TP=50)
```

| | Count |
|---|-------|
| True Negative (TN) | 55 |
| False Positive (FP) | 3 |
| False Negative (FN) | 42 |
| True Positive (TP) | 50 |

## 4.3 Classification Report (Conv AE, sklearn)

```
              precision    recall  f1-score   support

        good       0.57      0.95      0.71        58
      defect       0.94      0.54      0.69        92

    accuracy                           0.70       150
   macro avg       0.76      0.75      0.70       150
weighted avg       0.80      0.70      0.70       150
```

## 4.4 Recall по типам дефектов (Conv AE)

| Тип дефекта | Count | Recall | Mean error |
|-------------|-------|--------|------------|
| cut_outer_insulation | 10 | **100.0%** | 0.1869 |
| missing_cable | 12 | **91.7%** | 0.1784 |
| cut_inner_insulation | 14 | **78.6%** | 0.1689 |
| cable_swap | 12 | **66.7%** | 0.1580 |
| combined | 11 | **54.5%** | 0.1573 |
| bent_wire | 13 | **23.1%** | 0.1493 |
| missing_wire | 10 | **10.0%** | 0.1364 |
| poke_insulation | 10 | **0.0%** | 0.1363 |
| good (FPR) | 58 | FP: **5.2%** (3 images) | — |

## 4.5 Альтернативный порог (balanced, анализ)

| Метрика | Production (p90) | Balanced alt |
|---------|------------------|--------------|
| Threshold | 0.157750 | 0.133943 |
| Accuracy | 0.7000 | **0.7467** |
| F1 | 0.6897 | **0.8041** |
| Recall | 0.5435 | выше |
| AUC-ROC | 0.8199 | 0.8199 |

Balanced: `target<=12` total errors → 38 errors на test (больше FP на good).

## 4.6 Графики обучения и evaluation

| Файл | Описание | Статус |
|------|----------|--------|
| `assets/results/training_curves.png` | Train / val MSE loss по эпохам | ✅ |
| `assets/results/roc_curve.png` | ROC curve (AUC ≈ 0.82) | ✅ |
| `assets/results/confusion_matrix.png` | Confusion matrix | ✅ |
| `assets/results/score_distribution.png` | Распределение scores good vs defect | ✅ |
| `assets/results/per_defect_recall.png` | Recall по типам дефектов | ✅ |
| `reports/summary.md` | Авто-отчёт `scripts/evaluate.py` | ✅ |

## 4.7 Примеры правильных и неправильных предсказаний

| Файл | Содержание | Статус |
|------|------------|--------|
| `assets/results/errors/false_positives.png` | Good → ошибочно DEFECT | ✅ |
| `assets/results/errors/false_negatives.png` | Defect → ошибочно GOOD | ✅ |

Галереи генерируются `scripts/evaluate.py` (original | reconstruction | heatmap).

**Дополнительно в Streamlit:** вкладка Evaluation → Error Analysis (FP/FN thumbnails по категориям).

---

# 5. Feature Analysis

## 5.1 Какие признаки изучает модель

Модель (Conv AE / U-Net) обучается восстанавливать **статистику нормального кабеля**:

- периодический паттерн жил и их расположение;
- форма и цвет изоляции;
- текстура фона и освещение;
- глобальная геометрия кадра.

**Аномалия** = регионы, где реконструкция систематически хуже → высокий pixel-wise absolute error → heatmap.

## 5.2 Анализ feature maps

**Реализовано** в Streamlit, вкладка **「Feature Analysis」** (`app/feature_analysis.py`, `app/app.py`).

| Возможность | Описание |
|-------------|----------|
| Hook-слои Conv AE | `enc1`, `enc2`, `enc3`, `enc4` |
| Hook-слои U-Net | `inc`, `down1`, `down2`, `down3`, `bottleneck` |
| Визуализация | Сетка activation maps (до 16 каналов), mean shallow/deep maps |
| Источники | Upload одного фото **или** все ~150 test-изображений по категориям |
| Отделение от Evaluation | **Отдельная вкладка**, не смешивается с метриками |

**Пример размеров активаций (Conv AE, input 256×256):**
- enc1: 32 × 128 × 128
- enc4: 256 × 16 × 16

**Пример размеров (U-Net):**
- inc: 32 × 256 × 256
- bottleneck: 256 × 16 × 16

## 5.3 Анализ фильтров

**Реализовано** в Streamlit → Feature Analysis → секция **「Learned filters」**.

| Параметр | Значение |
|----------|----------|
| Слой | Первый Conv2d encoder |
| Conv AE | `enc1[0]` — Conv2d(3→32, k=3) |
| U-Net | `inc.block[0]` — Conv2d(3→32, k=3) |
| Визуализация | Сетка до 32 RGB-фильтров (нормализованных) |

## 5.4 Какие дефекты модель определяет лучше всего (Conv AE)

| Ранг | Тип | Recall | Почему |
|------|-----|--------|--------|
| 1 | cut_outer_insulation | 100% | Крупное структурное нарушение, высокий mean error (0.187) |
| 2 | missing_cable | 91.7% | Сильное отсутствие материала |
| 3 | cut_inner_insulation | 78.6% | Заметная локальная аномалия изоляции |

## 5.5 Какие дефекты определяются хуже всего и почему

| Тип | Recall | Mean error | Причина |
|-----|--------|------------|---------|
| poke_insulation | **0%** | 0.1363 | Тонкий локальный прокол; error ниже порога, близок к good |
| missing_wire | **10%** | 0.1364 | Одна жила из многих — AE «дорисовывает» недостающее |
| bent_wire | **23.1%** | 0.1493 | Геометрическое отклонение без сильного изменения текстуры |
| combined | **54.5%** | 0.1573 | Смешанные мелкие аномалии |

**Архитектурная причина (Conv AE):** FC bottleneck (256-dim на всё изображение) **теряет fine-grained spatial detail**. U-Net с skip connections теоретически лучше для мелких дефектов, но в текущем обучении **не превзошёл** Conv AE на test metrics.

---

# 6. Hyperparameter Tuning

## 6.1 Проведённые эксперименты

| # | Эксперимент | Изменение | Результат |
|---|-------------|-----------|-----------|
| 1 | Категория датасета | metal_nut | AUC ~**0.56** (почти random) — отклонено |
| 2 | Категория датасета | **cable** | AUC ~**0.82** — принято как production |
| 3 | Категория (промежуточно) | bottle (тест) | AUC ~0.95, F1 ~0.95 — **не в финальном scope** |
| 4 | `latent_dim` | 512 → **256** | Улучшение anomaly separation на cable |
| 5 | Scoring method | mean → max → **topk** | topk лучше для локальных дефектов |
| 6 | `topk_percent` | 5 → 3 → **20** | **20%** — лучший баланс на cable (production) |
| 7 | Threshold | fixed, p95, **p90**, balanced | **p90** — production (низкий FPR 3/58) |
| 8 | Learning rate | 2e-4 → **1e-4**; fine-tune 5e-5, 1e-5 | Сходимость к epoch 112 |
| 9 | Loss | MSE vs MSE+SSIM | SSIM weight 0.1 в config; доминирует MSE |
| 10 | Architecture | Conv AE vs **U-Net AE** | U-Net: val loss ниже, **test AUC ~0.50** — хуже |
| 11 | Augmentation | rotation 10° → **3°**, no vertical flip | Сохранение структуры кабеля |
| 12 | Early stopping / scheduler / grad clip | включены | Стабильное обучение |

## 6.2 Гиперпараметры, которые менялись

`category`, `img_size`, `latent_dim`, `base_channels`, `learning_rate`, `batch_size`, `epochs`, `early_stopping_patience`, `score_method`, `topk_percent`, `threshold_percentile`, `threshold` mode, `architecture`, augmentation (flip, rotation, brightness, contrast), `mse_weight`, `ssim_weight`, `device`.

## 6.3 Наибольший прирост качества

1. **Смена категории на `cable`** — с AUC ~0.56 (metal_nut) до ~0.82.
2. **`topk` scoring (20%)** — существенный прирост vs mean pixel error.
3. **`latent_dim=256`** — лучше separation vs 512.
4. **Порог p90 на val/good** — FPR 3/58 при приемлемом recall.

## 6.4 Не проводилось

- Grid search / Optuna / automated HPO
- K-fold cross-validation
- Systematic batch size sweep

---

# 7. Baseline Comparison

## 7.1 VGG / ResNet / другие pretrained модели

**Не используются.** Сравнение с VGG, ResNet, EfficientNet **не реализовано**.

Обоснование проекта: сравнение **двух собственных custom CNN-архитектур** (требование задания — custom architecture).

## 7.2 Сравнение custom-моделей: Conv AE vs U-Net AE

Обе модели оценены на **одном test set** (150 images), каждая со **своим порогом** (val/good p90).

| Метрика | Conv AE (production) | U-Net AE (experimental) |
|---------|----------------------|-------------------------|
| **Parameters** | 34,699,939 | 4,615,235 |
| **Best epoch** | 112 | 115 |
| **Val loss (MSE)** | 0.007457 | 0.000494 |
| **Threshold** | 0.157750 | 0.015020 |
| **Accuracy** | **0.7000** | 0.4533 |
| **Precision** | **0.9434** | 0.6563 |
| **Recall** | **0.5435** | 0.2283 |
| **F1** | **0.6897** | 0.3387 |
| **AUC-ROC** | **0.8199** | 0.5019 |

### Confusion Matrix — Conv AE

```
[[55,  3],
 [42, 50]]
```

### Confusion Matrix — U-Net

```
[[47, 11],
 [71, 21]]
```

**Вывод:** Conv AE — **production**. U-Net имеет ниже val loss, но **хуже generalization** на test (AUC ~0.50 ≈ random). Требует доработки обучения / threshold calibration.

## 7.3 Дополнительный baseline: Pixel Statistics

Реализован в `scripts/evaluate.py` (не основной в Streamlit UI).

| Метрика | Conv AE | Pixel Baseline |
|---------|---------|----------------|
| Accuracy | **0.7000** | 0.6133 |
| Precision | **0.9434** | 0.6133 |
| Recall | 0.5435 | **1.0000** |
| F1 | 0.6897 | **0.7603** |
| AUC-ROC | **0.8199** | **0.5555** |

Pixel baseline предсказывает почти всё как DEFECT (высокий recall, нулевая специфичность). **AUC Conv AE значительно выше.**

## 7.4 Сравнительная таблица всех моделей в проекте

| Модель | Тип | Params | Test Acc | Precision | Recall | F1 | AUC |
|--------|-----|--------|----------|-----------|--------|-----|-----|
| **Conv AE** | Custom CNN AE | 34.7M | **0.70** | **0.94** | **0.54** | **0.69** | **0.82** |
| **U-Net AE** | Custom CNN U-Net AE | 4.6M | 0.45 | 0.66 | 0.23 | 0.34 | 0.50 |
| Pixel statistics | Non-DL baseline | — | 0.61 | 0.61 | 1.00 | 0.76 | 0.56 |
| VGG / ResNet | Pretrained classifier | — | — | — | — | — | **не реализовано** |

**В Streamlit (Evaluation):** автоматическое сравнение **Conv AE vs U-Net** (bar chart + metrics).

---

# 8. Deployment

## 8.1 Технология деплоя

**Streamlit** — веб-интерфейс для инспекции, feature analysis и evaluation.

Дополнительно:
- **CLI** — `scripts/predict.py`, `scripts/evaluate.py`
- **Jupyter** — `notebooks/01_experiments.ipynb`, `02_evaluation.ipynb`

**Не используется:** Flask, FastAPI, Gradio, Docker (пока).

## 8.2 Полная структура приложения

```
app/
├── app.py                 # Streamlit main (3 вкладки)
├── utils.py               # inference, evaluation, model presets
├── visualizations.py      # matplotlib figures для Streamlit
└── feature_analysis.py    # feature maps & filter visualization

src/                       # shared ML core (dataset, model, train, evaluate)
scripts/                   # CLI entry points
models/                    # checkpoints + threshold.json
config.yaml                # единый конфиг
```

## 8.3 Как запускается приложение

```bash
cd /Users/user/PycharmProjects/Learning/AI/projects/defectvision
source .venv/bin/activate
streamlit run app/app.py
```

URL: `http://localhost:8501` (port из `config.yaml` → `app.port: 8501`)

## 8.4 Пользовательский сценарий

### Sidebar
- Выбор модели: **Conv AE (production)** / **U-Net (experimental)**
- Checkpoint info: epoch, val loss, parameters
- Слайдер threshold (или auto из `threshold.json`)
- Кнопка Reload model

### Вкладка 1: Inspection
1. Upload одного или нескольких изображений
2. Batch summary table (файл, GOOD/DEFECT, error, confidence)
3. Для каждого: original vs reconstructed, heatmap, overlay, verdict

### Вкладка 2: Feature Analysis (отдельно от Evaluation)
1. **Learned filters** — сетка первых 32 conv-фильтров
2. **Feature maps** — upload или все test-изображения по категориям
3. Выбор слоя для детальной сетки (enc1–enc4 или U-Net layers)

### Вкладка 3: Evaluation
1. Run evaluation на полном test set (150 images)
2. Метрики по категориям + overall accuracy
3. Full metrics: Precision, Recall, F1, AUC, confusion matrix
4. Visualizations: ROC, score distribution, F1 vs threshold, per-defect recall
5. **Conv AE vs U-Net** comparison (обе custom-модели)
6. Error gallery: FP / FN thumbnails
7. CSV export

### CLI predict
```bash
python scripts/predict.py --image path/to/image.png
python scripts/predict.py --image path/to/image.png --save
```

## 8.5 Скриншоты работы приложения

| Файл | Статус |
|------|--------|
| `assets/results/demo_screenshot.png` | **Placeholder** — реальный скриншот Streamlit **не сохранён** |
| `assets/results/*.png` | ✅ Evaluation plots (ROC, CM, distributions) |
| `assets/results/errors/*.png` | ✅ FP/FN galleries |

**Для submission:** сделать скриншоты вкладок Inspection, Feature Analysis, Evaluation.

---

# 9. Assignment Coverage

Обозначения **A/B/C/D** соответствуют **Learning Outcomes LO1–LO4** (Pearson BTEC HN Computing, Unit 15, Issue 4, May 2023).  
**P** = Pass, **M** = Merit, **D** = Distinction.

---

### A.P1 (LO1 — P1): Describe the fundamental aspects of Artificial Intelligence

| | |
|---|---|
| **Выполнен** | **Частично** — технически в проекте; для зачёта нужен **письменный раздел** в submission |
| **Чем закрывается** | DefectVision демонстрирует ML, computer vision, anomaly detection, unsupervised learning, intelligent inspection pipeline |
| **Что нужно** | Написать 1–2 страницы: ANI, ML pipeline, intelligent agents, data-driven decisions; связать с проектом |

---

### A.P2 (LO1 — P2): Describe types and areas of application

| | |
|---|---|
| **Выполнен** | **Частично** |
| **Чем закрывается** | Manufacturing QA, cable defect detection, MVTec AD, computer vision в промышленности |
| **Что нужно** | Описать application area + 2–3 других примера AI in manufacturing (с ссылками на literature) |

---

### A.M1 (LO1 — M1): Analyse advantages and disadvantages of AI in an application area

| | |
|---|---|
| **Выполнен** | **Нет** (требуется аналитический текст) |
| **Чем закрывается** | Косвенно: FP/FN trade-off, unsupervised vs supervised, recall по типам дефектов |
| **Что нужно** | Таблица pros/cons: cost, speed, false alarms, labeled data, worker impact |

---

### B.P3 (LO2 — P3): Investigate deployment approaches, techniques, tools

| | |
|---|---|
| **Выполнен** | **Да** (технически) |
| **Чем закрывается** | PyTorch, Streamlit, YAML config, CLI, MPS/CUDA device auto-selection, modular `src/` |
| **Что нужно** | Текстовое сравнение альтернатив (Flask vs Streamlit, cloud vs on-prem) в written report |

---

### B.P4 (LO2 — P4): Compare advantages and challenges of tools/techniques

| | |
|---|---|
| **Выполнен** | **Да** (технически) |
| **Чем закрывается** | Conv AE vs U-Net; topk vs mean scoring; MSE vs SSIM; augmentation choices |
| **Что нужно** | Расширить в тексте: PyTorch ecosystem, supervised CNN vs unsupervised AE |

---

### B.M2 (LO2 — M2): Demonstrate how approaches and tools work together

| | |
|---|---|
| **Выполнен** | **Да** |
| **Чем закрывается** | End-to-end: `prepare_data` → `train` → `evaluate` → `threshold.json` → Streamlit (Inspection + Feature Analysis + Evaluation) |
| **Что нужно** | Pipeline diagram + demo screenshots / video для submission |

---

### B.D1 (LO2 — D1): Evaluate impact of deploying AI on users and organisations

| | |
|---|---|
| **Выполнен** | **Нет** |
| **Чем закрывается** | — |
| **Что нужно** | Эссе: влияние на QA-операторов, стоимость простоя, доверие к AI, организационные риски |

---

### C.P5 (LO3 — P5): Investigate technical implementation of an AI-based system

| | |
|---|---|
| **Выполнен** | **Да** |
| **Чем закрывается** | Полный код: dataset, 2 custom CNN architectures, training, evaluation, deployment |
| **Что нужно** | Включить architecture diagram + этот report в submission |

---

### C.P6 (LO3 — P6): Explore technical options to enhance performance

| | |
|---|---|
| **Выполнен** | **Да** |
| **Чем закрывается** | Эксперименты §6; notebooks; U-Net; topk; threshold modes; latent_dim |
| **Что нужно** | Оформить experiments table в written assignment |

---

### C.P7 (LO3 — P7): Modify an AI-based system to enhance performance

| | |
|---|---|
| **Выполнен** | **Да** |
| **Чем закрывается** | topk 20%, threshold p90, cable-only, Streamlit evaluation + feature analysis, U-Net experiment |
| **Что нужно** | Явно описать до/после: metal_nut AUC 0.56 → cable AUC 0.82 |

---

### C.M3 (LO3 — M3): Demonstrate technical modification with benchmarking

| | |
|---|---|
| **Выполнен** | **Да** |
| **Чем закрывается** | Benchmark Conv AE vs U-Net; per-defect metrics; ROC/AUC; pixel baseline в evaluate.py |
| **Что нужно** | Улучшить U-Net до конкурентного уровня (опционально для усиления) |

---

### C.D2 (LO3 — D2): Evaluate your own role in improving the AI system

| | |
|---|---|
| **Выполнен** | **Нет** (рефлексивный текст) |
| **Чем закрывается** | — |
| **Что нужно** | 500–800 слов: ваши решения, ошибки (U-Net fail), lessons learned |

---

### D.P8 (LO4 — P8): Investigate security and ethical issues

| | |
|---|---|
| **Выполнен** | **Нет** |
| **Чем закрывается** | — |
| **Что нужно** | Раздел: bias, FN risk (пропуск брака), data privacy, model robustness |

---

### D.P9 (LO4 — P9): Discuss technical challenges in managing/maintaining Intelligent Systems

| | |
|---|---|
| **Выполнен** | **Частично** |
| **Чем закрывается** | Threshold drift, retraining, checkpoint management, config-driven deployment, model switcher |
| **Что нужно** | MLOps: versioning, monitoring FPR/FNR, dataset shift |

---

### D.M4 (LO4 — M4): Review legal implications and security risks

| | |
|---|---|
| **Выполнен** | **Нет** |
| **Чем закрывается** | — |
| **Что нужно** | GDPR, liability за пропущенный дефект, MVTec license |

---

### D.D3 (LO4 — D3): Analyse technical and ethical challenges while appreciating opportunities

| | |
|---|---|
| **Выполнен** | **Нет** |
| **Чем закрывается** | Косвенно через метрики и trade-offs |
| **Что нужно** | Интегральный анализ: opportunities (automation, heatmap) vs challenges (subtle defects, explainability) |

---

# 10. Remaining Work (приоритет для Distinction)

## Критический приоритет

1. **Письменный submission Unit 15** — теоретические разделы LO1/LO4 (P1, P2, P8, P9, M1, M4, D1, D2, D3) на основе этого `report.md`.
2. **Рефлексия D2** — ваша роль, решения, ошибки, выводы.
3. **Этика и legal (P8, M4, D3)** — отдельная глава с привязкой к manufacturing QA.
4. **Скриншоты Streamlit** — Inspection, Feature Analysis, Evaluation (заменить placeholder).

## Высокий приоритет

5. **Улучшить recall subtle defects** — poke_insulation (0%), missing_wire (10%): patch scoring, PatchCore, или доработка U-Net.
6. **Зафиксировать training time** — logged run с `time` и hardware spec.
7. **Pipeline diagram** — для B.M2 и submission.

## Средний приоритет

8. **Доработать U-Net** — чтобы benchmark M3 был сильнее (сейчас AUC ~0.50).
9. **Grad-CAM / XAI overlay** — дополнительная explainability.
10. **Видео-демо** (2–3 мин) для submission.

## Низкий приоритет

11. Docker / reproducible deployment.
12. CI — автоматический `evaluate.py` на push.
13. Multi-class defect classifier (если преподаватель требует именно classification CNN).

---

# Приложение A: Команды воспроизведения

```bash
cd /Users/user/PycharmProjects/Learning/AI/projects/defectvision
source .venv/bin/activate

python scripts/prepare_data.py
python scripts/train.py
python scripts/evaluate.py
streamlit run app/app.py
python scripts/predict.py --image data/processed/cable/test/poke_insulation/000.png
```

## Production artifacts

| Файл | Описание |
|------|----------|
| `models/conv_ae_best.pth` | Production checkpoint (epoch 112, val MSE 0.007457) |
| `models/unet_best.pth` | Experimental U-Net (epoch 115) |
| `models/threshold.json` | threshold 0.157750, architecture conv_ae, topk 20% |
| `reports/summary.md` | Авто-отчёт evaluate.py |

---

# Приложение B: Итоговая сводка статуса

| Область | Статус |
|---------|--------|
| Dataset & preprocessing | ✅ Полностью |
| Custom CNN architectures (Conv AE + U-Net) | ✅ Полностью |
| Training pipeline | ✅ Полностью |
| Test metrics & plots | ✅ Полностью |
| Feature map / filter analysis | ✅ Streamlit Feature Analysis tab |
| Model comparison (Conv AE vs U-Net) | ✅ Streamlit Evaluation |
| VGG/ResNet comparison | ❌ Не реализовано (не требуется — две custom модели) |
| Train/Val classification accuracy | ❌ N/A (unsupervised reconstruction) |
| Streamlit deployment (3 tabs) | ✅ Работает |
| Demo screenshots | ❌ Placeholder only |
| Unit 15 written theory (LO1, LO4, D/M) | ❌ Требуется в submission |
| Alignment «Custom CNN classifier» vs AE | ⚠️ Требует явного обоснования в written report |

---

*Документ сгенерирован на основе состояния репозитория DefectVision на 1 июня 2026. Метрики Conv AE и U-Net верифицированы запуском evaluation pipeline на test set (150 images).*
