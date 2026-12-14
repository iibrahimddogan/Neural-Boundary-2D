#pragma once

enum class TaskType
{
    Classification,
    Regression
};

struct Network
{
    int numLayers = 0;
    int* layerSizes = nullptr;
    int* wOffset = nullptr;
    int* bOffset = nullptr;
    int totalWeights = 0;
    int totalBiases = 0;
    double* W = nullptr;
    double* b = nullptr;
};

void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma);

void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized);

void regression_target_parameters(const double* targets, int numSample, double* outMid, double* outScale);

void normalize_regression_targets(const double* targets, int numSample, double mid, double scale, double* normalized);

double denormalize_regression_value(double normVal, double mid, double scale);

double* init_array_random(int len);

int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel);

Network create_network(int inputDim, const int* hiddenSizes, int numHiddenLayers, int outputDim);

void init_network_random(Network& net);

void free_network(Network& net);

double* train_fcn(const double* samples, const int* classTargets, const double* regressionTargets, int numSample, Network& net,
TaskType taskType, int classCount, double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);

int Test_Forward(const double* x, const Network& net, int classCount);

double Test_Forward_Regression(const double* x, const Network& net);
