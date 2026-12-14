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

int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel);

Network create_network(int inputDim, const int* hiddenSizes, int numHiddenLayers, int outputDim);

void init_network_random(Network& net);

void free_network(Network& net);

double* train_fcn(const double* samples, const int* targets, int numSample, Network& net, int classCount,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);

double* train_regression_fcn(const double* samples, const double* targets, int numSample, Network& net,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError);

int Test_Forward(const double* x, const Network& net, int classCount);

double Test_Forward_Regression(const double* x, const Network& net);
