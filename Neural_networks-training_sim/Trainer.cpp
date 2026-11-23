#include "Trainer.h"
#include "Process.h"
#include <QPen>
#include <QBrush>
#include <QColor>
#include <QFrame>
#include <QString>
#include <QFileDialog>
#include <QGraphicsEllipseItem>
#include <QGraphicsPixmapItem>
#include <QImage>
#include <QPixmap>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>

static const QColor Colors[9] = {
    QColor(228,  26,  28),   // 1 - red
    QColor( 55, 126, 184),   // 2 - blue
    QColor( 77, 175,  74),   // 3 - green
    QColor(152,  78, 163),   // 4 - purple
    QColor(255, 127,   0),   // 5 - orange
    QColor(166,  86,  40),   // 6 - brown
    QColor(247, 129, 191),   // 7 - pink
    QColor(  0, 160, 160),   // 8 - cyan
    QColor( 80,  80,  80)    // 9 - dark gray
};

PlaneScene::PlaneScene(QObject* parent) : QGraphicsScene(parent)
{
    setSceneRect(-400, -400, 800, 800);

    QPen gridPen(QColor(120, 120, 120), 1);
    for (int i = -400; i <= 400; i += 100) {
        addLine(i, -400, i, 400, gridPen);
        addLine(-400, i, 400, i, gridPen);
    }

    QPen axisPen(Qt::black, 2);
    addLine(-400, 0, 400, 0, axisPen);
    addLine(0, -400, 0, 400, axisPen);
}

void PlaneScene::mousePressEvent(QGraphicsSceneMouseEvent* event)
{
    QPointF p = event->scenePos();
    emit pointClicked(p.x(), -p.y());
    QGraphicsScene::mousePressEvent(event);
}

Trainer::Trainer(QWidget* parent) : QMainWindow(parent)
{
    ui.setupUi(this);
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    scene = new PlaneScene(this);
    ui.xy_plane->setScene(scene);
    ui.xy_plane->setFrameShape(QFrame::NoFrame);
    ui.xy_plane->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    ui.xy_plane->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    connect(scene, &PlaneScene::pointClicked, this, &Trainer::onPointClicked);
    connect(ui.SaveButton, &QPushButton::clicked, this, &Trainer::save_data);
    connect(ui.LoadButton, &QPushButton::clicked, this, &Trainer::load_data);
    connect(ui.TrainButton, &QPushButton::clicked, this, &Trainer::train_network);
}

Trainer::~Trainer()
{
    delete[] sample;
    delete[] target;
}

bool Trainer::ensureInputDim()
{
    // Once samples exist, keep the locked inputDim to avoid corrupting buffer layout.
    if (numSample > 0)
        return true;

    inputDim = ui.Spinbox_InputDim->value();

    if (inputDim == 0)
    {
        statusBar()->showMessage("Set Input Dim first");
        return false;
    }

    if (inputDim > 8)
    {
        statusBar()->showMessage("Input Dim must be at most 8");
        return false;
    }

    return true;
}

void Trainer::clearData()
{
    delete[] sample;
    delete[] target;
    sample = nullptr;
    target = nullptr;
    numSample = 0;
    capacity = 0;

    PlaneScene* oldScene = scene;
    scene = new PlaneScene(this);
    ui.xy_plane->setScene(scene);
    delete oldScene;
    decisionMap = nullptr;
    connect(scene, &PlaneScene::pointClicked, this, &Trainer::onPointClicked);

    ui.Spinbox_InputDim->setEnabled(true);
}

void Trainer::onPointClicked(double x, double y)
{
    if (!ensureInputDim())
        return;

    int cls = ui.Spinbox_Class->value() - 1;

    if (cls < 0 || cls >= 9)
    {
        statusBar()->showMessage("Class must be between 1 and 9");
        return;
    }

    double feature[8] = {0};
    feature[0] = x;

    if (inputDim >= 2)
        feature[1] = y;

    addPoint(feature, cls);

    QColor c = Colors[cls];
    QGraphicsEllipseItem* dot = scene->addEllipse(x - 4, -y - 4, 8, 8, QPen(c), QBrush(c));
    dot->setZValue(1);

    statusBar()->showMessage(QString("x = %1   y = %2   class: %3   points: %4")
        .arg(x, 0, 'f', 1)
        .arg(y, 0, 'f', 1)
        .arg(cls + 1)
        .arg(numSample));
}

void Trainer::addPoint(const double* x, int cls)
{
    if (numSample == capacity)
    {
        int new_capacity = (capacity == 0) ? 8 : capacity * 2;

        double* new_sample = new double[new_capacity * inputDim];
        int* new_target = new int[new_capacity];

        for (int i = 0; i < numSample * inputDim; i++)
            new_sample[i] = sample[i];

        for (int i = 0; i < numSample; i++)
            new_target[i] = target[i];

        delete[] sample;
        delete[] target;

        sample = new_sample;
        target = new_target;
        capacity = new_capacity;
    }

    for (int d = 0; d < inputDim; d++)
        sample[inputDim * numSample + d] = x[d];

    target[numSample] = cls;
    numSample++;

    if (numSample == 1)
        ui.Spinbox_InputDim->setEnabled(false);
}

void Trainer::save_data()
{
    if (!ensureInputDim())
        return;

    if (numSample == 0)
    {
        statusBar()->showMessage("No points to save");
        return;
    }

    QString fileName = QFileDialog::getSaveFileName(this, "Save Data", "Samples.txt", "Text Files (*.txt)");
    if (fileName.isEmpty())
        return;

    std::ofstream file(std::filesystem::path(fileName.toStdWString()));

    if (!file.is_open())
    {
        statusBar()->showMessage("File could not be opened");
        return;
    }

    int class_count = 2;
    for (int i = 0; i < numSample; i++)
        if (target[i] + 1 > class_count)
            class_count = target[i] + 1;

    file << inputDim << " " << 400 << " " << 400 << " " << class_count << "\n";

    for (int i = 0; i < numSample; i++)
    {
        for (int d = 0; d < inputDim; d++)
            file << sample[inputDim * i + d] << " ";

        file << target[i] << "\n";
    }

    file.close();

    statusBar()->showMessage(QString("Saved %1 points: %2").arg(numSample).arg(fileName));
}

void Trainer::load_data()
{
    QString fileName = QFileDialog::getOpenFileName(this, "Load Data", "Samples.txt", "Text Files (*.txt)");
    if (fileName.isEmpty())
        return;

    std::ifstream file(std::filesystem::path(fileName.toStdWString()));

    if (!file.is_open())
    {
        statusBar()->showMessage("File could not be opened");
        return;
    }

    int dim, w, h, class_count;

    if (!(file >> dim >> w >> h >> class_count))
    {
        statusBar()->showMessage("Invalid file format");
        return;
    }

    if (dim < 1 || dim > 8 || w <= 0 || h <= 0 || class_count < 2)
    {
        statusBar()->showMessage("Invalid file format");
        return;
    }

    clearData();
    inputDim = dim;
    ui.Spinbox_InputDim->setValue(dim);

    double row[8] = {0};
    int label;

    while (true)
    {
        bool ok = true;

        for (int d = 0; d < inputDim; d++)
        {
            if (!(file >> row[d]))
            {
                ok = false;
                break;
            }
        }

        if (!ok)
            break;

        if (!(file >> label))
            break;

        if (label < 0 || label >= class_count || label > 8)
            continue;

        addPoint(row, label);

        const double drawX = row[0];
        const double drawY = (inputDim >= 2) ? row[1] : 0.0;

        QColor c = Colors[label];
        QGraphicsEllipseItem* dot = scene->addEllipse(drawX - 4, -drawY - 4, 8, 8, QPen(c), QBrush(c));
        dot->setZValue(1);
    }

    file.close();

    statusBar()->showMessage(QString("Loaded %1 points (dim=%2): %3")
        .arg(numSample)
        .arg(inputDim)
        .arg(fileName));
}

void Trainer::train_network()
{
    if (!ensureInputDim())
        return;

    const int N = numSample;

    if (N < 2)
    {
        statusBar()->showMessage("Add at least two points");
        return;
    }

    int labelToIndex[9];
    int indexToLabel[9];
    const int classCount = build_class_mapping(target, N, labelToIndex, indexToLabel);

    if (classCount < 0)
    {
        statusBar()->showMessage("Invalid class label");
        return;
    }

    if (classCount < 2)
    {
        statusBar()->showMessage("At least two different classes are required");
        return;
    }

    if (decisionMap)
    {
        scene->removeItem(decisionMap);
        delete decisionMap;
        decisionMap = nullptr;
    }

    double* mean = new double[inputDim];
    double* sigma = new double[inputDim];
    Z_Score_Parameters(sample, N, inputDim, mean, sigma);

    double* normalized = new double[N * inputDim];
    normalize_samples(sample, N, inputDim, mean, sigma, normalized);

    int* mappedTargets = new int[N];
    for (int i = 0; i < N; i++)
        mappedTargets[i] = labelToIndex[target[i]];

    // Professor's architecture: 1 output neuron for 2 classes, K neurons for K > 2 classes.
    const int neuronCount = (classCount == 2) ? 1 : classCount;
    double* W = init_array_random(neuronCount * inputDim);
    double* b = init_array_random(neuronCount);

    const double learningRate = ui.Spinbox_LearningRate->value();
    const double minError = ui.Spinbox_MinError->value() * N * neuronCount;
    const int maxEpoch = ui.Spinbox_MaxEpoch->value();

    int epoch = 0;
    double totalError = 0.0;
    double* errorHistory = train_fcn(normalized, mappedTargets, N,
                                     W, b, classCount, inputDim,
                                     learningRate, minError, maxEpoch,
                                     &epoch, &totalError);

    QRgb lightColors[9];
    for (int i = 0; i < 9; i++)
        lightColors[i] = Colors[i].lighter(160).rgb();

    QImage image(800, 800, QImage::Format_RGB32);
    double normX[8] = {0};

    for (int row = 0; row < 800; row++)
    {
        QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(row));

        if (inputDim >= 2)
            normX[1] = (400.0 - row - 0.5 - mean[1]) / sigma[1];

        for (int col = 0; col < 800; col++)
        {
            normX[0] = (-400.0 + col + 0.5 - mean[0]) / sigma[0];
            // Dimensions >= 2 are fixed at mean[d], so their normalized value is 0.0.
            const int pred = Test_Forward(normX, W, b, classCount, inputDim);
            line[col] = lightColors[indexToLabel[pred]];
        }
    }

    decisionMap = scene->addPixmap(QPixmap::fromImage(image));
    decisionMap->setPos(-400, -400);
    decisionMap->setZValue(-1);

    if (classCount == 2)
    {
        QString weightText;
        for (int d = 0; d < inputDim; d++)
            weightText += QString("%1 ").arg(W[d], 0, 'f', 4);

        statusBar()->showMessage(
            QString("epoch=%1  totalerror=%2  w=(%3)  b=%4")
                .arg(epoch)
                .arg(totalError)
                .arg(weightText.trimmed())
                .arg(b[0], 0, 'f', 4));
    }
    else
    {
        statusBar()->showMessage(
            QString("epoch=%1  totalerror=%2  classes=%3")
                .arg(epoch)
                .arg(totalError)
                .arg(classCount));
    }

    delete[] errorHistory;
    delete[] W;
    delete[] b;
    delete[] mappedTargets;
    delete[] normalized;
    delete[] mean;
    delete[] sigma;
}
