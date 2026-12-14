#pragma once

#include <QMainWindow>
#include <QGraphicsScene>
#include <QGraphicsSceneMouseEvent>
#include <vector>
#include "Process.h"
#include "ui_Trainer.h"

class QGraphicsPixmapItem;
class QGraphicsPathItem;
class ErrorGraphWidget;

class PlaneScene : public QGraphicsScene
{
    Q_OBJECT
public:
    explicit PlaneScene(QObject* parent = nullptr);

signals:
    void pointClicked(double x, double y);

protected:
    void mousePressEvent(QGraphicsSceneMouseEvent* event) override;
};

class Trainer : public QMainWindow
{
    Q_OBJECT
public:
    Trainer(QWidget* parent = nullptr);
    ~Trainer();

private slots:
    void onPointClicked(double x, double y);
    void onModeChanged(int index);
    void onHiddenLayersChanged(int count);
    void onClassChanged(int cls);
    void save_data();
    void load_data();
    void clear_clicked();
    void train_network();

private:
    Ui::TrainerClass ui;
    PlaneScene* scene = nullptr;
    ErrorGraphWidget* errorGraph = nullptr;

    TaskType currentMode = TaskType::Classification;

    double* sample = nullptr;
    int* target = nullptr;
    double* regTarget = nullptr;
    int numSample = 0;
    int capacity = 0;
    int inputDim = 2;

    QGraphicsPixmapItem* decisionMap = nullptr;
    QGraphicsPathItem* regressionCurve = nullptr;

    bool ensureInputDim();
    void ensureCapacity();
    void addClassificationPoint(const double* x, int cls);
    void addRegressionPoint(double x, double y);
    void clearData();
    void clearVisualResults();
    bool parseHiddenLayers(std::vector<int>& outHiddenSizes, QString& outError) const;
    QString hiddenExampleText(int count) const;
    void updateClassSwatch();
};
