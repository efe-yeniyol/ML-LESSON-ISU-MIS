# Wine Quality Machine Learning Project

Bu proje, `Wine_Quality_ML_Final.docx` dosyasındaki Wine Quality sınıflandırma çalışmasını ayrı ayrı çalıştırılabilir Python dosyalarına böler.

Amaç, UCI Red Wine Quality veri setindeki `quality` değerini ikili sınıfa dönüştürmektir:

- `0`: düşük kalite, `quality <= 5`
- `1`: yüksek kalite, `quality >= 6`

Projede 8 makine öğrenmesi modeli eğitilir ve Accuracy, Precision, Recall, F1 ve ROC-AUC metrikleriyle karşılaştırılır.

## Klasör Yapısı

```text
.
├── data/                         # Veri seti ilk çalıştırmada buraya kaydedilir
├── outputs/                      # Grafikler, model dosyası ve sonuç CSV dosyası
├── scripts/
│   ├── 01_data_preprocessing.py  # Veri yükleme, hedef dönüşümü, outlier kontrolü
│   ├── 02_eda_plots.py           # Sınıf dağılımı, korelasyon ve histogram grafikleri
│   ├── 03_train_models.py        # 8 modeli eğitir ve kaydeder
│   └── 04_compare_models.py      # Sonuç tablosu, confusion matrix ve ROC grafikleri
├── src/wine_quality_ml/          # Ortak yardımcı kodlar
├── run_all.py                    # Tüm adımları sırayla çalıştırır
└── requirements.txt              # Gerekli Python paketleri
```

## Kurulum

Terminalde proje klasörüne gel:

```bash
cd /Users/efeyeniyol/Documents/Mlcodex
```

Sanal ortam oluştur:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Gerekli paketleri yükle:

```bash
pip install -r requirements.txt
```

macOS üzerinde gerçek XGBoost çalıştırmak için ayrıca OpenMP runtime gerekebilir:

```bash
brew install libomp
```

`libomp` yoksa kod çalışmaya devam eder; XGBoost yerine aynı boosting ailesinden `HistGradientBoostingClassifier` fallback modeli kullanılır.

İlk çalıştırmada veri seti UCI üzerinden otomatik indirilir ve `data/winequality-red.csv` olarak kaydedilir. İnternet yoksa dosyayı şu adresten manuel indir:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
```

Sonra bu konuma koy:

```text
/Users/efeyeniyol/Documents/Mlcodex/data/winequality-red.csv
```

## Tüm Projeyi Çalıştırma

```bash
python run_all.py
```

Bu komut sırasıyla veri ön işleme, EDA grafikleri, model eğitimi ve model karşılaştırmasını çalıştırır.

## Dosyaları Ayrı Ayrı Çalıştırma

Veri yükleme, hedef değişken oluşturma ve outlier kontrolü:

```bash
python scripts/01_data_preprocessing.py
```

EDA grafiklerini oluşturma:

```bash
python scripts/02_eda_plots.py
```

Modelleri eğitme:

```bash
python scripts/03_train_models.py
```

Modelleri karşılaştırma:

```bash
python scripts/04_compare_models.py
```

Not: `04_compare_models.py` çalışmadan önce `03_train_models.py` çalıştırılmış olmalıdır.

## Üretilen Çıktılar

Çıktılar `outputs/` klasörüne kaydedilir:

- `class_distribution.png`
- `correlation_heatmap.png`
- `feature_histograms.png`
- `trained_models.joblib`
- `model_results.csv`
- `confusion_matrices.png`
- `roc_curves.png`

## Model Listesi

Projede şu 8 model kullanılır:

- Logistic Regression
- Linear SVC
- SVM RBF
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- K-Nearest Neighbors

SMOTE yalnızca eğitim verisine uygulanır. Ölçekleme gereken modellerde `StandardScaler` pipeline içinde kullanılır; Decision Tree, Random Forest, Gradient Boosting ve XGBoost modelleri ölçekleme olmadan eğitilir.
