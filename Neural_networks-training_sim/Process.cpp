#include "Process.h"
#include <cmath>
#include <cstdlib>

void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma)
{
    if (numSample <= 0 || inputDim <= 0)
        return;

    for (int d = 0; d < inputDim; d++)
    {
        mean[d] = 0.0;
        sigma[d] = 0.0;
    }

    for (int i = 0; i < numSample; i++)
        for (int d = 0; d < inputDim; d++)
            mean[d] += data[i * inputDim + d];

    for (int d = 0; d < inputDim; d++)
        mean[d] /= numSample;

    for (int i = 0; i < numSample; i++)
    {
        for (int d = 0; d < inputDim; d++)
        {
            const double diff = data[i * inputDim + d] - mean[d];
            sigma[d] += diff * diff;
        }
    }

    for (int d = 0; d < inputDim; d++)
    {
        sigma[d] = std::sqrt(sigma[d] / numSample);

        if (sigma[d] < 1e-8)
            sigma[d] = 1.0;
    }
}

void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized)
{
    for (int i = 0; i < numSample; i++)
        for (int d = 0; d < inputDim; d++)
            normalized[i * inputDim + d] =
                (data[i * inputDim + d] - mean[d]) / sigma[d];
}

double* init_array_random(int len)
{
    if (len <= 0)
        return nullptr;

    double* arr = new double[len];
    for (int i = 0; i < len; i++)
        arr[i] = static_cast<double>(std::rand()) / RAND_MAX - 0.5;

    return arr;
}

int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel)
{
    bool used[9] = { false };

    for (int i = 0; i < 9; i++)
        labelToIndex[i] = -1;

    for (int i = 0; i < numSample; i++)
    {
        const int label = targets[i];

        if (label < 0 || label >= 9)
            return -1;

        used[label] = true;
    }

    int classCount = 0;

    for (int label = 0; label < 9; label++)
    {
        if (used[label])
        {
            labelToIndex[label] = classCount;
            indexToLabel[classCount] = label;
            classCount++;
        }
    }

    return classCount;
}

double* train_fcn(const double* samples, const int* targets, int numSample, double* W, double* b, int classCount, int inputDim,
                  double learningRate, double minError, int maxEpoch, int* outEpoch, double* outTotalError)
{
    if (numSample <= 0 || inputDim <= 0 || classCount < 2 || maxEpoch <= 0)
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    double* errorHistory = new double[maxEpoch];
    int epoch = 0;
    double totalError = 0.0;

    if (classCount == 2)
    {
        // Single output neuron for binary classification
        do
        {
            totalError = 0.0;

            for (int step = 0; step < numSample; step++)
            {
                double net = b[0];
                for (int j = 0; j < inputDim; j++)
                    net += W[j] * samples[step * inputDim + j];

                const double fnet = 2.0 / (1.0 + std::exp(-net)) - 1.0;
                const double fnetDer = 0.5 * (1.0 - fnet * fnet);

                const double d = (targets[step] == 0) ? 1.0 : -1.0;
                const double err = d - fnet;
                const double delta = learningRate * err * fnetDer;

                for (int j = 0; j < inputDim; j++)
                    W[j] += delta * samples[step * inputDim + j];

                b[0] += delta;
                totalError += 0.5 * err * err;
            }

            errorHistory[epoch] = totalError;
            epoch++;

        } while (totalError > minError && epoch < maxEpoch);
    }
    else
    {
        // Multi-category single layer (one-vs-rest, one neuron per class)
        double* net = new double[classCount];
        double* fnet = new double[classCount];
        double* fnetDer = new double[classCount];
        double* d = new double[classCount];
        double* delta = new double[classCount];
        double* error = new double[classCount];

        do
        {
            for (int k = 0; k < classCount; k++)
                error[k] = 0.0;

            for (int step = 0; step < numSample; step++)
            {
                // Forward pass
                for (int k = 0; k < classCount; k++)
                {
                    net[k] = b[k];
                    for (int j = 0; j < inputDim; j++)
                        net[k] += W[k * inputDim + j] * samples[step * inputDim + j];

                    fnet[k] = 2.0 / (1.0 + std::exp(-net[k])) - 1.0;
                    fnetDer[k] = 0.5 * (1.0 - fnet[k] * fnet[k]);
                }

                for (int k = 0; k < classCount; k++)
                    d[k] = (targets[step] == k) ? 1.0 : -1.0;

                for (int k = 0; k < classCount; k++)
                {
                    const double err = d[k] - fnet[k];
                    delta[k] = learningRate * err * fnetDer[k];

                    for (int j = 0; j < inputDim; j++)
                        W[k * inputDim + j] += delta[k] * samples[step * inputDim + j];

                    b[k] += delta[k];
                    error[k] += 0.5 * err * err;
                }
            }

            totalError = 0.0;
            for (int k = 0; k < classCount; k++)
                totalError += error[k];

            errorHistory[epoch] = totalError;
            epoch++;

        } while (totalError > minError && epoch < maxEpoch);

        delete[] net;
        delete[] fnet;
        delete[] fnetDer;
        delete[] d;
        delete[] delta;
        delete[] error;
    }

    if (outEpoch) *outEpoch = epoch;
    if (outTotalError) *outTotalError = totalError;

    return errorHistory;
}

int Test_Forward(const double* x, const double* W, const double* b, int classCount, int inputDim)
{
    if (classCount == 2)
    {
        double net = b[0];
        for (int j = 0; j < inputDim; j++)
            net += W[j] * x[j];

        return (net > 0.0) ? 0 : 1;
    }

    int bestClass = 0;
    double bestNet = -1e300;

    for (int k = 0; k < classCount; k++)
    {
        double net = b[k];
        for (int j = 0; j < inputDim; j++)
            net += W[k * inputDim + j] * x[j];

        if (net > bestNet)
        {
            bestNet = net;
            bestClass = k;
        }
    }

    return bestClass;
}
