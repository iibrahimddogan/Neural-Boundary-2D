# NeuralBoundary2D — Proje ve Fonksiyon Dokümantasyonu

Bu belge, **NeuralBoundary2D** projesindeki veri yapılarını, tekli pointer indeksleme matematiğini, tüm fonksiyonların ayrıntılı çalışma mantığını ve 4 temel test senaryosunu açıklar.

---

## 1. Proje Kapsamı ve 4 Temel Senaryo

Uygulama, 2B düzlemde (`[-400, 400]`) hem **Sınıflandırma (Classification)** hem **Regresyon (Regression)** görevlerini, **tek katmanlı** (`Hidden Layers = 0`) ve **çok katmanlı (MLP)** (`Hidden Layers >= 1`) ağlarla ve **momentum** desteğiyle eğitir; sol altta epoch bazlı toplam hata düşüşünü çizer.

| # | Senaryo | Arayüz Ayarı | Ağ Mimarisi ve Davranış |
|---|---|---|---|
| **1** | **Tek katmanlı regresyon (lineer çizgi)** | `Mode: Regression`, `Hidden Layers: 0` | `1 -> 1` lineer çıkışlı nöron; noktalar arasından tam düz doğru (`y = mx + c`) çizer ve denklemini özet panelinde gösterir. |
| **2** | **Çok katmanlı regresyon (parabol / eğri)** | `Mode: Regression`, `Hidden Layers: 1+` (örn. `10` veya `12 8`) | Ara katmanlarda bipolar sigmoid, çıkışta lineer aktivasyon; parabol ve polinom/dalga eğrilerini noktaların üzerinden geçirir. |
| **3** | **Tek katmanlı nöral ağ (sınıflandırma)** | `Mode: Classification`, `Hidden Layers: 0` | 2 sınıfta tek nöron (`2 -> 1`, tek doğrusal sınır), 3+ sınıfta one-vs-rest (`2 -> K`, doğrusal karar bölgeleri). |
| **4** | **Çok katmanlı nöral ağ (sınıflandırma)** | `Mode: Classification`, `Hidden Layers: 1+` (örn. `8` veya `12 8`) | XOR, iç içe halkalar gibi doğrusal olmayan veri kümelerini ayırır. |

---

## 2. Veri Yapıları (`Process.h`)

### `TaskType`
```cpp
enum class TaskType
{
    Classification,
    Regression
};
```
Eğitim ve tahmin fonksiyonlarının sınıflandırma mı yoksa regresyon mu çalıştıracağını belirler.

### `Network` (Tekli Pointer / Bitişik Bellek Mimarisi)
```cpp
struct Network
{
    int numLayers = 0;          // numHiddenLayers + 1 (1 = tek katman, >= 2 = çok katmanlı)
    int* layerSizes = nullptr;  // [inputDim, h1, ..., hH, outputDim] (uzunluk: numLayers + 1)
    int* wOffset = nullptr;     // l. katmanın ağırlıklarının W içindeki başlangıç indeksi
    int* bOffset = nullptr;     // l. katmanın bias/nöronlarının b içindeki başlangıç indeksi
    int totalWeights = 0;       // W dizisinin toplam eleman sayısı
    int totalBiases = 0;        // b dizisinin toplam eleman sayısı (gizli + çıkış nöron toplamı)
    double* W = nullptr;        // Tüm katmanların ağırlıkları tek düz dizide
    double* b = nullptr;        // Tüm katmanların biasları tek düz dizide
};
```

> **Neden ikili pointer (`double**`) yerine tekli pointer (`double*`)?**
> Tüm katmanların ağırlıkları bellekte tek parça (bitişik) tutulduğu için işlemci önbelleği (CPU cache) açısından daha hızlıdır ve tek `new[]` / `delete[]` ile yönetilir.

#### İndeksleme Matematiği (Somut Örnek: `2 -> 4 -> 3`)
- `numLayers = 2`, `layerSizes = [2, 4, 3]`
- **Katman 0 (`2 -> 4`):** `4 * 2 = 8` ağırlık, `4` bias → `wOffset[0] = 0`, `bOffset[0] = 0`
- **Katman 1 (`4 -> 3`):** `3 * 4 = 12` ağırlık, `3` bias → `wOffset[1] = 8`, `bOffset[1] = 4`
- `totalWeights = 20`, `totalBiases = 7`
- `l`. katmandaki `k`. nöronun `j`. giriş ağırlığı:
  ```cpp
  W[wOffset[l] + k * inSize + j]
  ```
- `l`. katmandaki `k`. nöronun biası, çıkışı ve gradyanı:
  ```cpp
  b[bOffset[l] + k]
  outputs[bOffset[l] + k]
  gradients[bOffset[l] + k]
  ```

---

## 3. `Process.h` ve `Process.cpp` Fonksiyonları

### Dahili Aktivasyon Fonksiyonları (`Process.cpp`)
- **`bipolar_sigmoid(double net)`**:
  ```text
  f(net) = 2 / (1 + e^(-net)) - 1
  ```
  Taşma (`overflow`) ve gereksiz hesap oluşmaması için `net > 16` durumunda `+1.0`, `net < -16` durumunda `-1.0` döndürür.
- **`bipolar_sigmoid_der(double fnet)`**:
  ```text
  f'(net) = 0.5 * (1 - f(net)^2)
  ```
- **`forward_to_last_net(const double* x, const Network& net, double* outNet)`**:
  Verilen normalize giriş vektörünü tüm gizli katmanlardan `bipolar_sigmoid` ile geçirip çıkış katmanının aktivasyon öncesi `net` değerlerini `outNet` dizisine yazar. 512 nörona kadar yığın (stack) tamponu kullandığı için `800×800` karar haritası çiziminde piksel başına heap bellek ayırmaz.

---

### 1. `Z_Score_Parameters`
```cpp
void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma);
```
- **Amacı:** Düzlem koordinatları `[-400, 400]` aralığında büyük sayılardır; doğrudan ağa verilirse `bipolar_sigmoid` hızla doyuma gider (`f' ≈ 0`). Bu fonksiyon her boyut için Z-score ortalama ve standart sapmasını hesaplar (hem sınıflandırma/regresyon `x` girişleri hem regresyon `y` hedefleri için kullanılır).
- **Parametreler:**
  - `data`: Ham verilerin tek boyutlu dizisi (`i`. örneğin `d`. boyutu `data[i * inputDim + d]`).
  - `numSample`: Toplam örnek sayısı (`N`).
  - `inputDim`: Özellik sayısı (sınıflandırmada `1..8`, regresyonda `1`).
  - `mean`: Çıktı dizisi (`inputDim` boyutlu). Ortalama: `μ_d = (1 / N) * Σ x_{i,d}`.
  - `sigma`: Çıktı dizisi (`inputDim` boyutlu). Standart sapma: `σ_d = sqrt((1 / N) * Σ (x_{i,d} - μ_d)^2)`. Tüm değerler aynıysa (`σ_d < 1e-8`) sıfıra bölünmeyi önlemek için `1.0` yapılır.
- **Dönüş değeri:** `void` (sonuçları `mean` ve `sigma` dizilerine yazar).

---

### 2. `normalize_samples`
```cpp
void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized);
```
- **Amacı:** `Z_Score_Parameters` ile bulunan istatistikleri kullanarak verileri ortalaması `0`, standart sapması `1` olacak şekilde ayrı bir `normalized` dizisine dönüştürür.
- **Formül:**
  ```text
  x_norm[i, d] = (x[i, d] - mean[d]) / sigma[d]
  ```
- **Neden ayrı dizi?** Orijinal ham noktaları düzlemde çizmek ve dosyaya kaydetmek için bozmamamız gerekir; eğitim yalnızca `normalized` kopyası üzerinden yürütülür.

---

### 3. `build_class_mapping`
```cpp
int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel);
```
- **Amacı:** Arayüzde 1–9 arası sınıf seçilebilir. Kullanıcı yalnızca örneğin **Sınıf 2** ve **Sınıf 7**'den nokta koyarsa, gereksiz yere 7 çıkış nöronlu ağ kurmak yerine aktif sınıfları `0` ve `1` olarak ardışık indekslere sıkıştırır.
- **Parametreler:**
  - `targets`: Ham sınıf etiketleri (`0..8`).
  - `numSample`: Toplam nokta sayısı.
  - `labelToIndex` (boyut 9): Ham sınıf etiketinden ağ içi indekse dönüşüm tablosu (kullanılmayanlar `-1`).
  - `indexToLabel` (boyut 9): Ağın tahmin ettiği indeksi ekrandaki doğru renge çevirmek için ters eşleme tablosu.
- **Dönüş değeri:** Kullanılan benzersiz sınıf sayısı (`classCount`).

---

### 4. `create_network`
```cpp
Network create_network(int inputDim, const int* hiddenSizes, int numHiddenLayers, int outputDim);
```
- **Amacı:** Verilen mimariye göre `Network` yapısının tüm tekli pointer dizilerini bellekte oluşturur.
- **Parametreler:**
  - `inputDim`: Giriş boyutu.
  - `hiddenSizes`: Gizli katman nöron sayıları dizisi (ör. `{12, 8}`). Tek katmanda `nullptr`.
  - `numHiddenLayers`: Gizli katman sayısı (`0` = tek katmanlı, `>= 1` = çok katmanlı).
  - `outputDim`: Çıkış nöronu sayısı (2 sınıf veya regresyonda `1`, 3+ sınıfta `classCount`).
- **İşleyiş:** `numLayers = numHiddenLayers + 1` olarak belirler; `layerSizes`, `wOffset`, `bOffset` dizilerini kurar; `totalWeights` ve `totalBiases` değerlerini hesaplayıp tek parça `W` ve `b` dizilerini sıfırlanmış halde ayırır.
- **Dönüş değeri:** Oluşturulmuş `Network` yapısı.

---

### 5. `init_network_random`
```cpp
void init_network_random(Network& net);
```
- **Amacı:** Ağırlık (`W`) ve bias (`b`) değerlerini `[-0.5, 0.5]` aralığında rastgele başlatarak nöronlar arası simetriyi kırar.

---

### 6. `free_network`
```cpp
void free_network(Network& net);
```
- **Amacı:** `create_network` ile ayrılan `W`, `b`, `wOffset`, `bOffset` ve `layerSizes` dinamik belleklerini `delete[]` ile serbest bırakır, pointer'ları `nullptr` ve sayaçları `0` yapar.

---

### 7. `train_fcn` (Sınıflandırma Eğitimi)
```cpp
double* train_fcn(const double* samples, const int* targets, int numSample, Network& net, int classCount,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);
```
- **Amacı:** Tek katmanlı (`numLayers == 1`) ve çok katmanlı (`numLayers >= 2`) sınıflandırma ağlarını defterdeki yapıya uygun şekilde, örnek bazlı (online) geri yayılım ve momentum ile eğitir.
- **Parametreler:**
  - `samples`: Z-score normalize edilmiş girişler (`samples[step * inputDim + j]`).
  - `targets`: `0..classCount-1` aralığında eşlenmiş sınıf hedefleri.
  - `numSample`: Örnek sayısı.
  - `net`: Eğitilecek ağ (`W` ve `b` yerinde güncellenir).
  - `classCount`: Aktif sınıf sayısı (`2` ise tek nöron `+1/-1`, `>= 3` ise `classCount` nöron one-vs-rest).
  - `learningRate` (`η`), `momentum` (`α`), `minError`, `maxEpoch`: Eğitim hiperparametreleri.
  - `outEpoch`, `outTotalError`: Eğitimin bittiği epoch ve son toplam hatayı döndüren çıktı pointer'ları.
- **Her adımdaki 4 aşama:**
  1. **İleri Yayılım (Forward Pass):** Tüm katmanlarda `bipolar_sigmoid(netSum)` uygulanır (`l == 0` için `samples[step * inputDim + j]`, sonraki katmanlarda `outputs[prevBase + j]`).
  2. **Çıkış Hatası ve Gradyanı:** `E = 0.5 * Σ (d_k - o_k)^2`, `gradients[lastBase + k] = (d_k - o_k) * bipolar_sigmoid_der(o_k)`.
  3. **Geri Yayılım (Backpropagation):** `numLayers >= 2` ise son gizli katmandan geriye doğru ağırlıklı gradyan toplamı çarpı `bipolar_sigmoid_der` hesaplanır (`numLayers == 1` iken otomatik atlanır).
  4. **Momentumlu Güncelleme:** Tüm katmanlarda önceki adım tamponları (`prev_dW`, `prev_db`) kullanılarak:
     ```text
     ΔW(t) = η * gradient * x + α * ΔW(t - 1)
     Δb(t) = η * gradient     + α * Δb(t - 1)
     ```
     uygulanır.
- **Dönüş değeri:** Her epoch'taki toplam hatayı tutan `errorHistory` dizisi (`double*`).

---

### 8. `train_regression_fcn` (Regresyon Eğitimi)
```cpp
double* train_regression_fcn(const double* samples, const double* targets, int numSample, Network& net,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);
```
- **Amacı:** Tek katmanlı (lineer doğru `y = mx + c`) ve çok katmanlı (parabol / polinom eğrisi) regresyon ağlarını momentumlu geri yayılım ile eğitir.
- **Parametreler:**
  - `samples`: Z-score normalize edilmiş `x` değerleri (`inputDim = 1`).
  - `targets`: Z-score normalize edilmiş `y` hedef değerleri.
  - `numSample`, `net`, `learningRate`, `momentum`, `minError`, `maxEpoch`, `outEpoch`, `outTotalError`: Eğitim parametreleri ve çıktıları.
- **`train_fcn`'den farkı:**
  - Gizli katmanlarda `bipolar_sigmoid`, çıkış katmanında (`l == numLayers - 1`) **lineer aktivasyon** (`outputs = netSum`) kullanılır.
  - Lineer çıkışın türevi `1.0` olduğu için çıkış gradyanı doğrudan `err = targets[step] - outputs[lastBase]` olur.
  - Tek katmanlı (`numLayers == 1`) olduğunda geri yayılım döngüsü atlanır ve doğrudan lineer doğru öğrenilir; çok katmanlı (`numLayers >= 2`) olduğunda gizli katmanlara geri yayılım yapılarak parabol/eğri öğrenilir.
- **Dönüş değeri:** Her epoch'taki toplam hatayı tutan `errorHistory` dizisi (`double*`).

---

### 9. `Test_Forward`
```cpp
int Test_Forward(const double* x, const Network& net, int classCount);
```
- **Amacı:** Sınıflandırma modunda normalize bir nokta `x` için tahmin edilen sınıf indeksini döndürür (`800×800` karar bölgesi haritasında ve doğruluk hesabında kullanılır).
- **İşleyiş:** `forward_to_last_net` ile çıkış `net` değerlerini hesaplar. `classCount == 2` ise `outNet[0] > 0` için `0`, değilse `1`; `classCount >= 3` ise en büyük `outNet[k]` değerine sahip sınıf indeksini döndürür.

---

### 10. `Test_Forward_Regression`
```cpp
double Test_Forward_Regression(const double* x, const Network& net);
```
- **Amacı:** Regresyon modunda normalize bir `x` değeri için ağın lineer çıkış tahminini (`y_norm`) döndürür. `Trainer.cpp` içinde `predY = normPred * ySigma + yMean` formülüyle gerçek düzlem koordinatına geri çevrilir.

---

## 4. Arayüz ve Grafik Bileşenleri

### `ErrorGraphWidget` (`ErrorGraphWidget.h` / `ErrorGraphWidget.cpp`)
- **`setErrorHistory(history, count)`**: `train_fcn` veya `train_regression_fcn` çıktısını kopyalar ve grafiği yeniden çizer.
- **`clear()`**: Grafik verisini temizler.
- **`paintEvent`**: `QPainter` ile sol altta (`800×190`) eksenleri, ızgarayı, başlangıç/son hata değerlerini ve epoch boyunca hata azalış eğrisini çizer (yüksek epoch sayılarında piksel kovası başına min/max örneklemesi uygular).

### `PlaneScene` ve `Trainer` (`Trainer.h` / `Trainer.cpp` / `Trainer.ui`)
- **`PlaneScene::mousePressEvent`**: `800×800` düzleme sol tıklandığında ekran Y eksenini matematiksel yöne çevirip (`-p.y()`) `pointClicked(x, y)` sinyalini gönderir.
- **`onModeChanged`**: `Classification` ve `Regression` modları arasında geçiş yapar; regresyonda `Input Dim = 1` kilitlenir ve `Class` seçimi kapatılır.
- **`onHiddenLayersChanged` / `parseHiddenLayers`**: `Hidden Layers` SpinBox'ı (`0..10`) ve boşlukla ayrılmış virgülsüz nöron metin kutusunu (örn. `12 8`) yönetir ve doğrular.
- **`onPointClicked` / `addClassificationPoint` / `addRegressionPoint`**: Tıklanan noktaları dinamik dizilere ekler ve düzleme çizer.
- **`save_data` / `load_data`**: Sınıflandırma (`<dim> 400 400 <classCount>`) ve Regresyon (`REGRESSION 1 400 400`) dosyalarını kaydeder ve otomatik tanıyarak yükler.
- **`clear_clicked` / `clearData`**: Tüm noktaları, karar haritasını / regresyon eğrisini, hata grafiğini ve özeti sıfırlar.
- **`train_network`**: Verileri Z-score normalize eder, `create_network` + `init_network_random` ardından moda göre `train_fcn` veya `train_regression_fcn` çağırır, hata grafiğini günceller; sınıflandırmada karar haritası + `% Accuracy`, regresyonda yeşil doğru/eğri + `RMSE (px)` (tek katmanda ayrıca `Line: y = mx + c` denklemi) üretip özet panelinde gösterir.
