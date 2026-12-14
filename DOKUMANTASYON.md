# NeuralBoundary2D — Proje ve Fonksiyon Dokümantasyonu

Bu belge, **NeuralBoundary2D** projesindeki veri yapılarını, tekli pointer indeksleme matematiğini, tüm fonksiyonların ayrıntılı çalışma mantığını ve 4 temel test senaryosunu açıklar.

---

## 1. Proje Kapsamı ve 4 Temel Senaryo

Uygulama, 2B düzlemde (`[-400, 400]`) hem **Sınıflandırma (Classification)** hem **Regresyon (Regression)** görevlerini, **tek katmanlı** (`Hidden Layers = 0`) ve **çok katmanlı (MLP)** (`Hidden Layers >= 1`) ağlarla ve **momentum** desteğiyle eğitir; sol altta epoch bazlı toplam hata düşüşünü çizer.

| # | Senaryo | Arayüz Ayarı | Ağ Mimarisi ve Davranış |
|---|---|---|---|
| **1** | **Tek katmanlı regresyon (lineer çizgi)** | `Mode: Regression`, `Hidden Layers: 0` | `1 -> 1` lineer çıkışlı nöron; noktalar arasından tam düz doğru ($y = mx + c$) çizer ve denklemini özet panelinde gösterir. |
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
- `l`. katmandaki `k`. nöronun biası, aktivasyonu ve deltası:
  ```cpp
  b[bOffset[l] + k]
  act[bOffset[l] + k]
  delta[bOffset[l] + k]
  ```

---

## 3. `Process.h` ve `Process.cpp` Fonksiyonları

### Dahili Aktivasyon Fonksiyonları (`Process.cpp`)
- **`bipolar_sigmoid(double net)`**:
  $$f(\text{net}) = \frac{2}{1 + e^{-\text{net}}} - 1$$
  Taşma (`overflow`) oluşmaması için `net > 500` durumunda `+1.0`, `net < -500` durumunda `-1.0` döndürür.
- **`bipolar_sigmoid_der(double fnet)`**:
  $$f'(\text{net}) = 0.5 \cdot (1 - f(\text{net})^2)$$
- **`forward_to_last_net(const double* x, const Network& net, double* outNet)`**:
  Verilen normalize giriş vektörünü tüm gizli katmanlardan `bipolar_sigmoid` ile geçirip çıkış katmanının aktivasyon öncesi `net` değerlerini `outNet` dizisine yazar. 512 nörona kadar yığın (stack) tamponu kullandığı için `800×800` karar haritası çiziminde piksel başına heap bellek ayırmaz.

---

### 1. `Z_Score_Parameters`
```cpp
void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma);
```
- **Amacı:** Düzlem koordinatları `[-400, 400]` aralığında büyük sayılardır; doğrudan ağa verilirse `bipolar_sigmoid` hızla doyuma gider ($f' \approx 0$). Bu fonksiyon her boyut için Z-score ortalama ve standart sapmasını hesaplar (hem sınıflandırma/regresyon $x$ girişleri hem regresyon $y$ hedefleri için kullanılır).
- **Parametreler:**
  - `data`: Ham verilerin tek boyutlu dizisi (`i`. örneğin `d`. boyutu `data[i * inputDim + d]`).
  - `numSample`: Toplam örnek sayısı ($N$).
  - `inputDim`: Özellik sayısı (sınıflandırmada `1..8`, regresyonda `1`).
  - `mean`: Çıktı dizisi (`inputDim` boyutlu). $\mu_d = \frac{1}{N}\sum_{i=0}^{N-1} x_{i,d}$.
  - `sigma`: Çıktı dizisi (`inputDim` boyutlu). $\sigma_d = \sqrt{\frac{1}{N}\sum_{i=0}^{N-1}(x_{i,d} - \mu_d)^2}$. Tüm değerler aynıysa ($\sigma_d < 10^{-8}$) sıfıra bölünmeyi önlemek için `1.0` yapılır.
- **Dönüş değeri:** `void` (sonuçları `mean` ve `sigma` dizilerine yazar).

---

### 2. `normalize_samples`
```cpp
void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized);
```
- **Amacı:** `Z_Score_Parameters` ile bulunan istatistikleri kullanarak verileri ortalaması `0`, standart sapması `1` olacak şekilde ayrı bir `normalized` dizisine dönüştürür.
- **Formül:**
  $$\hat{x}_{i,d} = \frac{x_{i,d} - \mu_d}{\sigma_d}$$
- **Neden ayrı dizi?** Orijinal ham noktaları düzlemde çizmek ve dosyaya kaydetmek için bozmamamız gerekir; eğitim yalnızca `normalized` kopyası üzerinden yürütülür.

---

### 3. `init_array_random`
```cpp
double* init_array_random(int len);
```
- **Amacı:** Verilen uzunlukta `[-0.5, 0.5]` aralığında rastgele `double` dizisi üreten genel amaçlı yardımcı fonksiyondur.
- **Parametre:** `len` (dizi uzunluğu).
- **Dönüş değeri:** `len <= 0` ise `nullptr`, aksi halde `new double[len]` ile ayrılmış rastgele dizinin adresi (çağıran taraf `delete[]` ile temizlemelidir).

---

### 4. `build_class_mapping`
```cpp
int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel);
```
- **Amacı:** Arayüzde 1–9 arası sınıf seçilebilir. Kullanıcı yalnızca örneğin **Sınıf 2** ve **Sınıf 7**'den nokta koyarsa, gereksiz yere 7 çıkış nöronlu ağ kurmak yerine aktif sınıfları `0` ve `1` olarak ardışık indekslere sıkıştırır.
- **Parametreler:**
  - `targets`: Ham sınıf etiketleri (`0..8`).
  - `numSample`: Toplam nokta sayısı.
  - `labelToIndex` (boyut 9): Ham sınıf etiketinden ağ içi indekse dönüşüm tablosu (kullanılmayanlar `-1`).
  - `indexToLabel` (boyut 9): Ağın tahmin ettiği indeksi ekrandaki doğru renge çevirmek için ters eşleme tablosu.
- **Dönüş değeri:** Kullanılan benzersiz sınıf sayısı (`classCount`). Geçersiz etiket (`< 0` veya `>= 9`) varsa `-1`.

---

### 5. `create_network`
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

### 6. `init_network_random`
```cpp
void init_network_random(Network& net);
```
- **Amacı:** Ağırlık (`W`) ve bias (`b`) değerlerini rastgele başlatarak nöronlar arası simetriyi kırar.
- **Ölçekleme:**
  - Tek katmanlı ağda (`numLayers == 1`): klasik `[-0.5, 0.5]`.
  - Çok katmanlı ağda (`numLayers > 1`): bipolar sigmoidin orijindeki eğimi `0.5` olduğundan, her katmanın giriş sayısına göre $\pm\sqrt{3 / n_{\text{in}}}$ (`0.5` ile `1.5` arasında sınırlandırılmış) aralığında rastgele değer atanır.

---

### 7. `free_network`
```cpp
void free_network(Network& net);
```
- **Amacı:** `create_network` ile ayrılan `W`, `b`, `wOffset`, `bOffset` ve `layerSizes` dinamik belleklerini `delete[]` ile serbest bırakır, pointer'ları `nullptr` ve sayaçları `0` yapar.

---

### 8. `train_fcn`
```cpp
double* train_fcn(const double* samples, const int* classTargets, const double* regressionTargets, int numSample, Network& net,
TaskType taskType, int classCount, double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);
```
- **Amacı:** Tek katmanlı ve çok katmanlı ağları, hem sınıflandırma hem regresyon modunda, momentumlu örnek bazlı (online) geri yayılım ile tek fonksiyonda eğitir.
- **Parametreler:**
  - `samples`: Z-score normalize edilmiş girişler (`numSample * inputDim`).
  - `classTargets`: Sınıflandırmada `0..classCount-1` hedefler (regresyonda `nullptr`).
  - `regressionTargets`: Regresyonda Z-score normalize $y$ hedefleri (sınıflandırmada `nullptr`).
  - `numSample`: Örnek sayısı.
  - `net`: Eğitilecek ağ (`W` ve `b` yerinde güncellenir).
  - `taskType`: `TaskType::Classification` veya `TaskType::Regression`.
  - `classCount`: Sınıflandırmadaki aktif sınıf sayısı (`2` ise tek nöron `+1/-1`, `>= 3` ise `classCount` nöron one-vs-rest).
  - `learningRate` ($\eta$), `momentum` ($\alpha$), `minError`, `maxEpoch`: Eğitim hiperparametreleri.
  - `outEpoch`, `outTotalError`: Eğitimin bittiği epoch ve son toplam hatayı döndüren çıktı pointer'ları.
- **Her adımdaki 4 aşama:**
  1. **İleri Yayılım (Forward Pass):** Gizli katmanlarda `bipolar_sigmoid`, çıkış katmanında sınıflandırma için `bipolar_sigmoid`, regresyon için lineer aktivasyon ($O = \text{net}$) uygulanır.
  2. **Çıkış Hatası ve Deltası:** $E = \frac{1}{2}\sum_k (d_k - O_k)^2$. Çıkış deltası sınıflandırmada $\delta_k = (d_k - O_k) f'(O_k)$, regresyonda lineer türev $f' = 1$ olduğu için $\delta_k = (d_k - O_k)$ olarak hesaplanır.
  3. **Geri Yayılım (Backpropagation):** `numLayers >= 2` ise son gizli katmandan geriye doğru $\delta_j^{(l)} = f'(a_j^{(l)}) \sum_k \delta_k^{(l+1)} W_{kj}^{(l+1)}$ hesaplanır (`numLayers == 1` iken otomatik atlanır).
  4. **Momentumlu Güncelleme:** Tüm katmanlarda önceki adım tamponları (`prev_dW`, `prev_db`) kullanılarak:
     $$\Delta W(t) = \eta \delta a_{\text{prev}} + \alpha \Delta W(t-1), \qquad \Delta b(t) = \eta \delta + \alpha \Delta b(t-1)$$
     uygulanır.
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
- **Amacı:** Regresyon modunda normalize bir `x` değeri için ağın lineer çıkış tahminini ($\hat{y}_{\text{norm}}$) döndürür. `Trainer.cpp` içinde `predY = normPred * ySigma + yMean` formülüyle gerçek düzlem koordinatına geri çevrilir.

---

## 4. Arayüz ve Grafik Bileşenleri

### `ErrorGraphWidget` (`ErrorGraphWidget.h` / `ErrorGraphWidget.cpp`)
- **`setErrorHistory(history, count)`**: `train_fcn` çıktısını kopyalar ve grafiği yeniden çizer.
- **`clear()`**: Grafik verisini temizler.
- **`paintEvent`**: `QPainter` ile sol altta (`800×190`) eksenleri, ızgarayı, başlangıç/son hata değerlerini ve epoch boyunca hata azalış eğrisini çizer (yüksek epoch sayılarında piksel kovası başına min/max örneklemesi uygular).

### `PlaneScene` ve `Trainer` (`Trainer.h` / `Trainer.cpp` / `Trainer.ui`)
- **`PlaneScene::mousePressEvent`**: `800×800` düzleme sol tıklandığında ekran Y eksenini matematiksel yöne çevirip (`-p.y()`) `pointClicked(x, y)` sinyalini gönderir.
- **`onModeChanged`**: `Classification` ve `Regression` modları arasında geçiş yapar; regresyonda `Input Dim = 1` kilitlenir ve `Class` seçimi kapatılır.
- **`onHiddenLayersChanged` / `parseHiddenLayers`**: `Hidden Layers` SpinBox'ı (`0..10`) ve boşlukla ayrılmış virgülsüz nöron metin kutusunu (örn. `12 8`) yönetir ve doğrular.
- **`onPointClicked` / `addClassificationPoint` / `addRegressionPoint`**: Tıklanan noktaları dinamik dizilere ekler ve düzleme çizer.
- **`save_data` / `load_data`**: Sınıflandırma (`<dim> 400 400 <classCount>`) ve Regresyon (`REGRESSION 1 400 400`) dosyalarını kaydeder ve otomatik tanıyarak yükler.
- **`clear_clicked` / `clearData`**: Tüm noktaları, karar haritasını / regresyon eğrisini, hata grafiğini ve özeti sıfırlar.
- **`train_network`**: Verileri Z-score normalize eder, `create_network` + `init_network_random` + `train_fcn` çağırır, hata grafiğini günceller; sınıflandırmada karar haritası + `% Accuracy`, regresyonda yeşil doğru/eğri + `RMSE (px)` (tek katmanda ayrıca `Line: y = mx + c` denklemi) üretip özet panelinde gösterir.
