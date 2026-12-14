#include "Trainer.h"
#include "ErrorGraphWidget.h"
#include "Process.h"
#include <QApplication>
#include <QBrush>
#include <QColor>
#include <QFile>
#include <QFileDialog>
#include <QFrame>
#include <QGraphicsEllipseItem>
#include <QGraphicsPathItem>
#include <QGraphicsPixmapItem>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPixmap>
#include <QRegularExpression>
#include <QRegularExpressionValidator>
#include <QString>
#include <QStringList>
#include <QTextStream>
#include <cmath>
#include <cstdlib>
#include <ctime>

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

    QPen gridPen(QColor(210, 215, 222), 1);
    for (int i = -400; i <= 400; i += 100) {
        addLine(i, -400, i, 400, gridPen);
        addLine(-400, i, 400, i, gridPen);
    }

    QPen axisPen(QColor(30, 41, 59), 2);
    addLine(-400, 0, 400, 0, axisPen);
    addLine(0, -400, 0, 400, axisPen);
}

void PlaneScene::mousePressEvent(QGraphicsSceneMouseEvent* event)
{
    if (event->button() == Qt::LeftButton)
    {
        const QPointF p = event->scenePos();
        if (p.x() >= -400.0 && p.x() <= 400.0 && p.y() >= -400.0 && p.y() <= 400.0)
            emit pointClicked(p.x(), -p.y());
    }
    QGraphicsScene::mousePressEvent(event);
}

Trainer::Trainer(QWidget* parent) : QMainWindow(parent)
{
    ui.setupUi(this);
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    scene = new PlaneScene(this);
    ui.xy_plane->setScene(scene);
    ui.xy_plane->setRenderHint(QPainter::Antialiasing, true);
    ui.xy_plane->setFrameShape(QFrame::Box);
    ui.xy_plane->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    ui.xy_plane->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    errorGraph = new ErrorGraphWidget(this);
    ui.rightLayout->addWidget(errorGraph, 1);

    // Allow digits and spaces only (no commas) for hidden neuron entry
    auto* neuronValidator = new QRegularExpressionValidator(QRegularExpression("^[0-9 ]*$"), this);
    ui.LineEdit_HiddenNeurons->setValidator(neuronValidator);

    connect(scene, &PlaneScene::pointClicked, this, &Trainer::onPointClicked);
    connect(ui.ComboBox_Mode, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &Trainer::onModeChanged);
    connect(ui.Spinbox_HiddenLayers, QOverload<int>::of(&QSpinBox::valueChanged), this, &Trainer::onHiddenLayersChanged);
    connect(ui.Spinbox_Class, QOverload<int>::of(&QSpinBox::valueChanged), this, &Trainer::onClassChanged);
    connect(ui.Checkbox_Momentum, &QCheckBox::toggled, ui.Spinbox_Momentum, &QDoubleSpinBox::setEnabled);
    connect(ui.SaveButton, &QPushButton::clicked, this, &Trainer::save_data);
    connect(ui.LoadButton, &QPushButton::clicked, this, &Trainer::load_data);
    connect(ui.ClearButton, &QPushButton::clicked, this, &Trainer::clear_clicked);
    connect(ui.TrainButton, &QPushButton::clicked, this, &Trainer::train_network);

    updateClassSwatch();
    onHiddenLayersChanged(ui.Spinbox_HiddenLayers->value());
}

Trainer::~Trainer()
{
    delete[] sample;
    delete[] target;
    delete[] regTarget;
}

void Trainer::updateClassSwatch()
{
    if (currentMode == TaskType::Regression)
    {
        ui.classColorSwatch->setStyleSheet("background-color: #1e293b; border: 1px solid #94a3b8;");
        return;
    }

    const int cls = ui.Spinbox_Class->value() - 1;
    if (cls >= 0 && cls < 9)
    {
        const QColor c = Colors[cls];
        ui.classColorSwatch->setStyleSheet(
            QString("background-color: rgb(%1, %2, %3); border: 1px solid #475569;")
                .arg(c.red())
                .arg(c.green())
                .arg(c.blue()));
    }
}

void Trainer::onClassChanged(int /*cls*/)
{
    updateClassSwatch();
}

QString Trainer::hiddenExampleText(int count) const
{
    static const int defaults[] = { 10, 8, 6, 5, 4, 4, 4, 4, 4, 4 };
    QStringList parts;
    for (int i = 0; i < count; i++)
        parts << QString::number(defaults[i < 10 ? i : 9]);
    return parts.join(" ");
}

void Trainer::onHiddenLayersChanged(int count)
{
    if (count <= 0)
    {
        ui.LineEdit_HiddenNeurons->setEnabled(false);
        ui.LineEdit_HiddenNeurons->clear();
        ui.LineEdit_HiddenNeurons->setPlaceholderText("Single layer (no hidden)");
    }
    else
    {
        ui.LineEdit_HiddenNeurons->setEnabled(true);
        ui.LineEdit_HiddenNeurons->setPlaceholderText(QString("e.g. %1").arg(hiddenExampleText(count)));
    }
}

void Trainer::onModeChanged(int index)
{
    const TaskType newMode = (index == 1) ? TaskType::Regression : TaskType::Classification;
    if (newMode == currentMode)
        return;

    currentMode = newMode;
    clearData();

    if (currentMode == TaskType::Regression)
    {
        inputDim = 1;
        ui.Spinbox_InputDim->setValue(1);
        ui.Spinbox_InputDim->setEnabled(false);
        ui.Spinbox_Class->setEnabled(false);

        statusBar()->showMessage("Regression mode: Hidden Layers = 0 draws a linear line, 1+ fits a parabola/curve");
    }
    else
    {
        inputDim = 2;
        ui.Spinbox_InputDim->setEnabled(true);
        ui.Spinbox_InputDim->setValue(2);
        ui.Spinbox_Class->setEnabled(true);
        statusBar()->showMessage("Classification mode: select class and click points on the plane");
    }

    updateClassSwatch();
}

bool Trainer::ensureInputDim()
{
    if (currentMode == TaskType::Regression)
    {
        inputDim = 1;
        return true;
    }

    if (numSample > 0)
        return true;

    inputDim = ui.Spinbox_InputDim->value();

    if (inputDim < 1 || inputDim > 8)
    {
        statusBar()->showMessage("Input Dim must be between 1 and 8");
        return false;
    }

    return true;
}

void Trainer::clearVisualResults()
{
    if (decisionMap)
    {
        scene->removeItem(decisionMap);
        delete decisionMap;
        decisionMap = nullptr;
    }

    if (regressionCurve)
    {
        scene->removeItem(regressionCurve);
        delete regressionCurve;
        regressionCurve = nullptr;
    }
}

void Trainer::clearData()
{
    delete[] sample;
    delete[] target;
    delete[] regTarget;
    sample = nullptr;
    target = nullptr;
    regTarget = nullptr;
    numSample = 0;
    capacity = 0;

    PlaneScene* oldScene = scene;
    scene = new PlaneScene(this);
    ui.xy_plane->setScene(scene);
    delete oldScene;
    decisionMap = nullptr;
    regressionCurve = nullptr;
    connect(scene, &PlaneScene::pointClicked, this, &Trainer::onPointClicked);

    if (errorGraph)
        errorGraph->clear();

    ui.label_Summary->setText("No training run yet.\nPlace points on the plane and click Train.");

    if (currentMode == TaskType::Classification)
        ui.Spinbox_InputDim->setEnabled(true);
    else
        ui.Spinbox_InputDim->setEnabled(false);
}

void Trainer::clear_clicked()
{
    clearData();
    statusBar()->showMessage("Cleared all points, visuals, and error history");
}

void Trainer::ensureCapacity()
{
    if (numSample < capacity)
        return;

    const int newCapacity = (capacity == 0) ? 16 : capacity * 2;

    double* newSample = new double[newCapacity * inputDim];
    int* newTarget = new int[newCapacity];
    double* newRegTarget = new double[newCapacity];

    for (int i = 0; i < numSample * inputDim; i++)
        newSample[i] = sample[i];

    for (int i = 0; i < numSample; i++)
    {
        newTarget[i] = target[i];
        newRegTarget[i] = regTarget[i];
    }

    delete[] sample;
    delete[] target;
    delete[] regTarget;

    sample = newSample;
    target = newTarget;
    regTarget = newRegTarget;
    capacity = newCapacity;
}

void Trainer::addClassificationPoint(const double* x, int cls)
{
    ensureCapacity();

    for (int d = 0; d < inputDim; d++)
        sample[inputDim * numSample + d] = x[d];

    target[numSample] = cls;
    regTarget[numSample] = 0.0;
    numSample++;

    if (numSample == 1)
        ui.Spinbox_InputDim->setEnabled(false);
}

void Trainer::addRegressionPoint(double x, double y)
{
    inputDim = 1;
    ensureCapacity();

    sample[numSample] = x;
    target[numSample] = 0;
    regTarget[numSample] = y;
    numSample++;
}

void Trainer::onPointClicked(double x, double y)
{
    if (!ensureInputDim())
        return;

    if (currentMode == TaskType::Regression)
    {
        addRegressionPoint(x, y);

        const QColor ptColor(30, 41, 59);
        QGraphicsEllipseItem* dot = scene->addEllipse(x - 4.0, -y - 4.0, 8.0, 8.0,
                                                      QPen(Qt::white, 1.0),
                                                      QBrush(ptColor));
        dot->setZValue(1);

        statusBar()->showMessage(QString("Regression point: x = %1   y = %2   points: %3")
            .arg(x, 0, 'f', 1)
            .arg(y, 0, 'f', 1)
            .arg(numSample));
        return;
    }

    const int cls = ui.Spinbox_Class->value() - 1;
    if (cls < 0 || cls >= 9)
    {
        statusBar()->showMessage("Class must be between 1 and 9");
        return;
    }

    double feature[8] = { 0 };
    feature[0] = x;
    if (inputDim >= 2)
        feature[1] = y;

    addClassificationPoint(feature, cls);

    const QColor c = Colors[cls];
    QGraphicsEllipseItem* dot = scene->addEllipse(x - 4.0, -y - 4.0, 8.0, 8.0, QPen(c), QBrush(c));
    dot->setZValue(1);

    statusBar()->showMessage(QString("x = %1   y = %2   class: %3   points: %4")
        .arg(x, 0, 'f', 1)
        .arg(y, 0, 'f', 1)
        .arg(cls + 1)
        .arg(numSample));
}

bool Trainer::parseHiddenLayers(std::vector<int>& outHiddenSizes, QString& outError) const
{
    outHiddenSizes.clear();
    const int hiddenCount = ui.Spinbox_HiddenLayers->value();

    if (hiddenCount == 0)
        return true;

    const QString raw = ui.LineEdit_HiddenNeurons->text().trimmed();
    const QStringList tokens = raw.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);

    if (tokens.size() != hiddenCount)
    {
        outError = QString("Enter %1 neuron count(s) separated by spaces (e.g. %2)")
                       .arg(hiddenCount)
                       .arg(hiddenExampleText(hiddenCount));
        return false;
    }

    for (const QString& tok : tokens)
    {
        bool ok = false;
        const int neurons = tok.toInt(&ok);
        if (!ok || neurons < 1 || neurons > 512)
        {
            outError = "Each hidden layer must have between 1 and 512 neurons";
            return false;
        }
        outHiddenSizes.push_back(neurons);
    }

    return true;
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

    const QString defaultName = (currentMode == TaskType::Regression) ? "RegressionSamples.txt" : "Samples.txt";
    const QString fileName = QFileDialog::getSaveFileName(this, "Save Data", defaultName, "Text Files (*.txt)");
    if (fileName.isEmpty())
        return;

    QFile file(fileName);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text))
    {
        statusBar()->showMessage("File could not be opened");
        return;
    }

    QTextStream out(&file);

    if (currentMode == TaskType::Regression)
    {
        out << "REGRESSION 1 400 400\n";
        for (int i = 0; i < numSample; i++)
            out << sample[i] << " " << regTarget[i] << "\n";
    }
    else
    {
        int classCount = 2;
        for (int i = 0; i < numSample; i++)
            if (target[i] + 1 > classCount)
                classCount = target[i] + 1;

        out << inputDim << " 400 400 " << classCount << "\n";

        for (int i = 0; i < numSample; i++)
        {
            for (int d = 0; d < inputDim; d++)
                out << sample[inputDim * i + d] << " ";
            out << target[i] << "\n";
        }
    }

    file.close();
    statusBar()->showMessage(QString("Saved %1 points: %2").arg(numSample).arg(fileName));
}

void Trainer::load_data()
{
    const QString fileName = QFileDialog::getOpenFileName(this, "Load Data", "Samples.txt", "Text Files (*.txt)");
    if (fileName.isEmpty())
        return;

    QFile file(fileName);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    {
        statusBar()->showMessage("File could not be opened");
        return;
    }

    QTextStream in(&file);
    QString firstToken;
    if (!(in >> firstToken))
    {
        statusBar()->showMessage("Invalid file format");
        return;
    }

    if (firstToken == "REGRESSION")
    {
        int dim = 0, w = 0, h = 0;
        if (!(in >> dim >> w >> h) || dim != 1 || w <= 0 || h <= 0)
        {
            statusBar()->showMessage("Invalid regression file format");
            return;
        }

        // Switch mode cleanly to Regression
        if (currentMode != TaskType::Regression)
            ui.ComboBox_Mode->setCurrentIndex(1);
        else
            clearData();

        double xVal = 0.0, yVal = 0.0;
        while (in >> xVal >> yVal)
        {
            addRegressionPoint(xVal, yVal);
            const QColor ptColor(30, 41, 59);
            QGraphicsEllipseItem* dot = scene->addEllipse(xVal - 4.0, -yVal - 4.0, 8.0, 8.0,
                                                          QPen(Qt::white, 1.0),
                                                          QBrush(ptColor));
            dot->setZValue(1);
        }

        file.close();
        statusBar()->showMessage(QString("Loaded %1 regression points: %2").arg(numSample).arg(fileName));
        return;
    }

    bool okDim = false;
    const int dim = firstToken.toInt(&okDim);
    int w = 0, h = 0, classCount = 0;

    if (!okDim || !(in >> w >> h >> classCount))
    {
        statusBar()->showMessage("Invalid file format");
        return;
    }

    if (dim < 1 || dim > 8 || w <= 0 || h <= 0 || classCount < 2)
    {
        statusBar()->showMessage("Invalid file format");
        return;
    }

    if (currentMode != TaskType::Classification)
        ui.ComboBox_Mode->setCurrentIndex(0);
    else
        clearData();

    inputDim = dim;
    ui.Spinbox_InputDim->setValue(dim);

    double row[8] = { 0 };
    int label = 0;

    while (!in.atEnd())
    {
        bool ok = true;
        for (int d = 0; d < inputDim; d++)
        {
            if (!(in >> row[d]))
            {
                ok = false;
                break;
            }
        }

        if (!ok)
            break;

        if (!(in >> label))
            break;

        if (label < 0 || label >= classCount || label > 8)
            continue;

        addClassificationPoint(row, label);

        const double drawX = row[0];
        const double drawY = (inputDim >= 2) ? row[1] : 0.0;

        const QColor c = Colors[label];
        QGraphicsEllipseItem* dot = scene->addEllipse(drawX - 4.0, -drawY - 4.0, 8.0, 8.0, QPen(c), QBrush(c));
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

    std::vector<int> hiddenSizes;
    QString parseError;
    if (!parseHiddenLayers(hiddenSizes, parseError))
    {
        statusBar()->showMessage(parseError);
        return;
    }

    const int numHidden = static_cast<int>(hiddenSizes.size());
    const double learningRate = ui.Spinbox_LearningRate->value();
    const double momentum = ui.Checkbox_Momentum->isChecked() ? ui.Spinbox_Momentum->value() : 0.0;
    const int maxEpoch = ui.Spinbox_MaxEpoch->value();

    int labelToIndex[9];
    int indexToLabel[9];
    int classCount = 0;
    int outputDim = 1;

    if (currentMode == TaskType::Classification)
    {
        classCount = build_class_mapping(target, N, labelToIndex, indexToLabel);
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
        outputDim = (classCount == 2) ? 1 : classCount;
    }
    else
    {
        outputDim = 1;
    }

    clearVisualResults();

    QApplication::setOverrideCursor(Qt::WaitCursor);

    double* mean = new double[inputDim];
    double* sigma = new double[inputDim];
    Z_Score_Parameters(sample, N, inputDim, mean, sigma);

    double* normalized = new double[N * inputDim];
    normalize_samples(sample, N, inputDim, mean, sigma, normalized);

    int* mappedTargets = nullptr;
    double* normRegTargets = nullptr;
    double yMean = 0.0;
    double ySigma = 1.0;

    if (currentMode == TaskType::Classification)
    {
        mappedTargets = new int[N];
        for (int i = 0; i < N; i++)
            mappedTargets[i] = labelToIndex[target[i]];
    }
    else
    {
        Z_Score_Parameters(regTarget, N, 1, &yMean, &ySigma);
        normRegTargets = new double[N];
        normalize_samples(regTarget, N, 1, &yMean, &ySigma, normRegTargets);
    }

    Network net = create_network(inputDim, hiddenSizes.empty() ? nullptr : hiddenSizes.data(), numHidden, outputDim);
    init_network_random(net);

    const double minError = ui.Spinbox_MinError->value() * N * outputDim;

    int epoch = 0;
    double totalError = 0.0;
    double* errorHistory = nullptr;
    if (currentMode == TaskType::Classification)
    {
        errorHistory = train_fcn(normalized, mappedTargets, N, net, classCount,
        learningRate, momentum, minError, maxEpoch, &epoch, &totalError);
    }
    else
    {
        errorHistory = train_regression_fcn(normalized, normRegTargets, N, net,
        learningRate, momentum, minError, maxEpoch, &epoch, &totalError);
    }

    // Plot error decay over epochs in bottom-left graph
    errorGraph->setErrorHistory(errorHistory, epoch);

    // Build readable architecture string, e.g. "2 -> 10 -> 8 -> 3"
    QStringList archParts;
    for (int l = 0; l <= net.numLayers; l++)
        archParts << QString::number(net.layerSizes[l]);
    const QString archStr = archParts.join(" -> ");
    const QString layerTypeStr = (numHidden == 0) ? "Single Layer" : QString("MLP (%1 hidden)").arg(numHidden);
    const QString momStr = ui.Checkbox_Momentum->isChecked()
                               ? QString("On (alpha = %1)").arg(momentum, 0, 'f', 2)
                               : "Off";

    if (currentMode == TaskType::Classification)
    {
        // Render 800x800 decision boundary map
        QRgb lightColors[9];
        for (int i = 0; i < 9; i++)
            lightColors[i] = Colors[i].lighter(160).rgb();

        QImage image(800, 800, QImage::Format_RGB32);
        double normX[8] = { 0 };

        for (int row = 0; row < 800; row++)
        {
            QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(row));

            if (inputDim >= 2)
                normX[1] = (400.0 - row - 0.5 - mean[1]) / sigma[1];

            for (int col = 0; col < 800; col++)
            {
                normX[0] = (-400.0 + col + 0.5 - mean[0]) / sigma[0];
                const int pred = Test_Forward(normX, net, classCount);
                line[col] = lightColors[indexToLabel[pred]];
            }
        }

        decisionMap = scene->addPixmap(QPixmap::fromImage(image));
        decisionMap->setPos(-400, -400);
        decisionMap->setZValue(-1);

        // Compute training accuracy
        int correct = 0;
        for (int i = 0; i < N; i++)
        {
            const int pred = Test_Forward(normalized + i * inputDim, net, classCount);
            if (pred == mappedTargets[i])
                correct++;
        }
        const double acc = 100.0 * correct / N;

        QString summary = QString(
            "Mode: Classification (%1 classes)\n"
            "Type: %2\n"
            "Architecture: %3\n"
            "Momentum: %4\n"
            "Epoch: %5 / %6\n"
            "Total Error: %7\n"
            "Avg Error/Sample: %8\n"
            "Accuracy: %9 / %10 (%11%)")
            .arg(classCount)
            .arg(layerTypeStr)
            .arg(archStr)
            .arg(momStr)
            .arg(epoch)
            .arg(maxEpoch)
            .arg(totalError, 0, 'f', 6)
            .arg(totalError / N, 0, 'f', 6)
            .arg(correct)
            .arg(N)
            .arg(acc, 0, 'f', 1);

        if (numHidden == 0 && classCount == 2)
        {
            QString weightText;
            for (int d = 0; d < inputDim; d++)
                weightText += QString("%1 ").arg(net.W[d], 0, 'f', 4);
            summary += QString("\nWeights: (%1)  b=%2").arg(weightText.trimmed()).arg(net.b[0], 0, 'f', 4);
        }

        ui.label_Summary->setText(summary);
        statusBar()->showMessage(
            QString("Classification done | arch=%1 | epoch=%2 | totalError=%3 | acc=%4%")
                .arg(archStr)
                .arg(epoch)
                .arg(totalError, 0, 'f', 6)
                .arg(acc, 0, 'f', 1));
    }
    else if (!std::isfinite(totalError))
    {
        errorGraph->clear();
        ui.label_Summary->setText(
            QString("Mode: Regression (y = f(x))\n"
                    "Architecture: %1\n"
                    "Training diverged at epoch %2.\n"
                    "Try a smaller Learning Rate or Momentum.")
                .arg(archStr)
                .arg(epoch));
        statusBar()->showMessage("Training diverged — lower Learning Rate or Momentum");
    }
    else
    {
        // Draw smooth fitted regression line/curve across the entire x-axis [-400, 400]
        QPainterPath path;
        bool started = false;

        for (int col = 0; col < 800; col++)
        {
            const double x = -400.0 + col + 0.5;
            const double nx = (x - mean[0]) / sigma[0];
            const double normPred = Test_Forward_Regression(&nx, net);
            const double predY = normPred * ySigma + yMean;

            if (!std::isfinite(predY))
                continue;

            const QPointF pt(x, -predY);
            if (!started)
            {
                path.moveTo(pt);
                started = true;
            }
            else
            {
                path.lineTo(pt);
            }
        }

        QPen curvePen(QColor(34, 160, 70), 2.5);
        curvePen.setCapStyle(Qt::RoundCap);
        curvePen.setJoinStyle(Qt::RoundJoin);
        regressionCurve = scene->addPath(path, curvePen);
        regressionCurve->setZValue(0);

        // Compute regression RMSE in plane units (pixels)
        double sqErrSum = 0.0;
        for (int i = 0; i < N; i++)
        {
            const double normPred = Test_Forward_Regression(normalized + i, net);
            const double predY = normPred * ySigma + yMean;
            const double diff = predY - regTarget[i];
            sqErrSum += diff * diff;
        }
        const double rmse = std::sqrt(sqErrSum / N);

        QString summary = QString(
            "Mode: Regression (y = f(x))\n"
            "Type: %1\n"
            "Architecture: %2\n"
            "Momentum: %3\n"
            "Epoch: %4 / %5\n"
            "Total Error: %6\n"
            "Avg Error/Sample: %7\n"
            "RMSE: %8 px")
            .arg(layerTypeStr)
            .arg(archStr)
            .arg(momStr)
            .arg(epoch)
            .arg(maxEpoch)
            .arg(totalError, 0, 'f', 6)
            .arg(totalError / N, 0, 'f', 6)
            .arg(rmse, 0, 'f', 2);

        if (numHidden == 0)
        {
            const double slope = net.W[0] * (ySigma / sigma[0]);
            const double intercept = yMean + ySigma * net.b[0] - slope * mean[0];
            summary += QString("\nLine: y = %1x %2 %3")
                .arg(slope, 0, 'f', 4)
                .arg(intercept >= 0.0 ? "+" : "-")
                .arg(std::abs(intercept), 0, 'f', 2);
        }

        ui.label_Summary->setText(summary);
        statusBar()->showMessage(
            QString("Regression done | arch=%1 | epoch=%2 | totalError=%3 | RMSE=%4 px")
                .arg(archStr)
                .arg(epoch)
                .arg(totalError, 0, 'f', 6)
                .arg(rmse, 0, 'f', 2));
    }

    QApplication::restoreOverrideCursor();

    delete[] errorHistory;
    free_network(net);
    delete[] mappedTargets;
    delete[] normRegTargets;
    delete[] normalized;
    delete[] mean;
    delete[] sigma;
}
