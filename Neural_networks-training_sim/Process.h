#pragma once

void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma);

void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized);

double* init_array_random(int len);

int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel);

double* train_fcn(const double* samples, const int* targets, int numSample, double* W, double* b, int classCount, int inputDim,
                  double learningRate, double minError, int maxEpoch,
                  int* outEpoch, double* outTotalError);

int Test_Forward(const double* x, const double* W, const double* b, int classCount, int inputDim);
