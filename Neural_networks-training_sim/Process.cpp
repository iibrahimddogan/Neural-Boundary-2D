#include "Process.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace
{
constexpr int kMaxStackNeurons = 512;

inline double bipolar_sigmoid(double net)
{
    if (net > 500.0)
        return 1.0;
    if (net < -500.0)
        return -1.0;

    return 2.0 / (1.0 + std::exp(-net)) - 1.0;
}

inline double bipolar_sigmoid_der(double fnet)
{
    return 0.5 * (1.0 - fnet * fnet);
}
}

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

void regression_target_parameters(const double* targets, int numSample, double* outMid, double* outScale)
{
    if (numSample <= 0)
    {
        if (outMid) *outMid = 0.0;
        if (outScale) *outScale = 1.0;
        return;
    }

    double minVal = targets[0];
    double maxVal = targets[0];
    for (int i = 1; i < numSample; i++)
    {
        if (targets[i] < minVal) minVal = targets[i];
        if (targets[i] > maxVal) maxVal = targets[i];
    }

    const double mid = 0.5 * (minVal + maxVal);
    const double halfRange = 0.5 * (maxVal - minVal);
    // Map [minVal, maxVal] into [-0.8, 0.8] so bipolar sigmoid (-1, 1) does not saturate at peaks.
    const double scale = (halfRange > 1e-8) ? (halfRange / 0.8) : 1.0;

    if (outMid) *outMid = mid;
    if (outScale) *outScale = scale;
}

void normalize_regression_targets(const double* targets, int numSample, double mid, double scale, double* normalized)
{
    for (int i = 0; i < numSample; i++)
        normalized[i] = (targets[i] - mid) / scale;
}

double denormalize_regression_value(double normVal, double mid, double scale)
{
    return normVal * scale + mid;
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

Network create_network(int inputDim, const int* hiddenSizes, int numHiddenLayers, int outputDim)
{
    Network net;

    if (inputDim <= 0 || outputDim <= 0 || numHiddenLayers < 0)
        return net;

    net.numLayers = numHiddenLayers + 1;
    net.layerSizes = new int[net.numLayers + 1];
    net.layerSizes[0] = inputDim;

    for (int i = 0; i < numHiddenLayers; i++)
        net.layerSizes[i + 1] = hiddenSizes[i];

    net.layerSizes[net.numLayers] = outputDim;

    net.wOffset = new int[net.numLayers];
    net.bOffset = new int[net.numLayers];
    net.totalWeights = 0;
    net.totalBiases = 0;

    for (int l = 0; l < net.numLayers; l++)
    {
        const int inSize = net.layerSizes[l];
        const int outSize = net.layerSizes[l + 1];
        net.wOffset[l] = net.totalWeights;
        net.bOffset[l] = net.totalBiases;
        net.totalWeights += outSize * inSize;
        net.totalBiases += outSize;
    }

    net.W = new double[net.totalWeights]();
    net.b = new double[net.totalBiases]();

    return net;
}

void init_network_random(Network& net)
{
    if (net.numLayers <= 0 || !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b)
        return;

    for (int l = 0; l < net.numLayers; l++)
    {
        const int inSize = net.layerSizes[l];
        const int outSize = net.layerSizes[l + 1];
        const int wBase = net.wOffset[l];
        const int bBase = net.bOffset[l];

        // Single layer keeps classic [-0.5, 0.5]; multilayer scales for bipolar sigmoid slope (f'(0)=0.5)
        double limit = 0.5;
        if (net.numLayers > 1)
            limit = std::clamp(std::sqrt(3.0 / static_cast<double>(inSize)), 0.5, 1.5);

        for (int i = 0; i < outSize * inSize; i++)
        {
            const double u = static_cast<double>(std::rand()) / RAND_MAX;
            net.W[wBase + i] = (2.0 * u - 1.0) * limit;
        }

        for (int k = 0; k < outSize; k++)
        {
            const double u = static_cast<double>(std::rand()) / RAND_MAX;
            net.b[bBase + k] = (2.0 * u - 1.0) * limit;
        }
    }
}

void free_network(Network& net)
{
    delete[] net.W;
    delete[] net.b;
    delete[] net.wOffset;
    delete[] net.bOffset;
    delete[] net.layerSizes;

    net.W = nullptr;
    net.b = nullptr;
    net.wOffset = nullptr;
    net.bOffset = nullptr;
    net.layerSizes = nullptr;
    net.totalWeights = 0;
    net.totalBiases = 0;
    net.numLayers = 0;
}

double* train_fcn(const double* samples, const int* classTargets, const double* regressionTargets, int numSample, Network& net,
TaskType taskType, int classCount, double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError)
{
    if (numSample <= 0 || net.numLayers <= 0 || !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b || maxEpoch <= 0)
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    if (taskType == TaskType::Classification && (!classTargets || classCount < 2))
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    if (taskType == TaskType::Regression && !regressionTargets)
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    const int L = net.numLayers;
    const int inputDim = net.layerSizes[0];
    const int outputDim = net.layerSizes[L];

    double* errorHistory = new double[maxEpoch];

    // Contiguous 1D buffers indexed via net.bOffset[l] and net.wOffset[l]
    double* act = new double[net.totalBiases]();
    double* delta = new double[net.totalBiases]();
    double* prev_dW = new double[net.totalWeights]();
    double* prev_db = new double[net.totalBiases]();

    int epoch = 0;
    double totalError = 0.0;

    do
    {
        totalError = 0.0;

        for (int step = 0; step < numSample; step++)
        {
            const double* inputVec = samples + step * inputDim;

            // 1. Forward pass across all layers (single layer: l=0; multilayer: l=0..L-1)
            for (int l = 0; l < L; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const double* prevAct = (l == 0) ? inputVec : (act + net.bOffset[l - 1]);
                const double* Wl = net.W + net.wOffset[l];
                const double* bl = net.b + net.bOffset[l];
                double* curAct = act + net.bOffset[l];

                for (int k = 0; k < outSize; k++)
                {
                    double sum = bl[k];
                    const int rowOffset = k * inSize;
                    for (int j = 0; j < inSize; j++)
                        sum += Wl[rowOffset + j] * prevAct[j];

                    curAct[k] = bipolar_sigmoid(sum);
                }
            }

            // 2. Output layer error and delta: delta_k = (d_k - o_k) * f'(net_k)
            const int last = L - 1;
            const double* outAct = act + net.bOffset[last];
            double* outDelta = delta + net.bOffset[last];

            for (int k = 0; k < outputDim; k++)
            {
                double d = 0.0;
                if (taskType == TaskType::Regression)
                {
                    d = regressionTargets[step];
                }
                else if (classCount == 2)
                {
                    d = (classTargets[step] == 0) ? 1.0 : -1.0;
                }
                else
                {
                    d = (classTargets[step] == k) ? 1.0 : -1.0;
                }

                const double err = d - outAct[k];
                outDelta[k] = err * bipolar_sigmoid_der(outAct[k]);
                totalError += 0.5 * err * err;
            }

            // 3. Backpropagate deltas through hidden layers (skipped automatically when L == 1)
            for (int l = last - 1; l >= 0; l--)
            {
                const int curSize = net.layerSizes[l + 1];
                const int nextSize = net.layerSizes[l + 2];
                const double* Wnext = net.W + net.wOffset[l + 1];
                const double* nextDelta = delta + net.bOffset[l + 1];
                const double* curAct = act + net.bOffset[l];
                double* curDelta = delta + net.bOffset[l];

                for (int j = 0; j < curSize; j++)
                {
                    double weightedSum = 0.0;
                    for (int k = 0; k < nextSize; k++)
                        weightedSum += nextDelta[k] * Wnext[k * curSize + j];

                    curDelta[j] = weightedSum * bipolar_sigmoid_der(curAct[j]);
                }
            }

            // 4. Weight and bias updates with momentum:
            //    dW(t) = lr * delta * prevAct + momentum * dW(t-1)
            for (int l = 0; l < L; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const int wBase = net.wOffset[l];
                const int bBase = net.bOffset[l];
                const double* prevAct = (l == 0) ? inputVec : (act + net.bOffset[l - 1]);
                const double* curDelta = delta + bBase;

                for (int k = 0; k < outSize; k++)
                {
                    const double lrDelta = learningRate * curDelta[k];
                    const int rowBase = wBase + k * inSize;

                    for (int j = 0; j < inSize; j++)
                    {
                        const int wIdx = rowBase + j;
                        const double dW = lrDelta * prevAct[j] + momentum * prev_dW[wIdx];
                        net.W[wIdx] += dW;
                        prev_dW[wIdx] = dW;
                    }

                    const int bIdx = bBase + k;
                    const double db = lrDelta + momentum * prev_db[bIdx];
                    net.b[bIdx] += db;
                    prev_db[bIdx] = db;
                }
            }
        }

        errorHistory[epoch] = totalError;
        epoch++;

    } while (totalError > minError && epoch < maxEpoch);

    delete[] act;
    delete[] delta;
    delete[] prev_dW;
    delete[] prev_db;

    if (outEpoch) *outEpoch = epoch;
    if (outTotalError) *outTotalError = totalError;

    return errorHistory;
}

static void forward_to_last_net(const double* x, const Network& net, double* outNet)
{
    const int L = net.numLayers;

    int maxHidden = 0;
    for (int l = 1; l < L; l++)
        if (net.layerSizes[l] > maxHidden)
            maxHidden = net.layerSizes[l];

    double stackA[kMaxStackNeurons];
    double stackB[kMaxStackNeurons];
    double* heapA = nullptr;
    double* heapB = nullptr;
    double* bufA = stackA;
    double* bufB = stackB;

    if (maxHidden > kMaxStackNeurons)
    {
        heapA = new double[maxHidden];
        heapB = new double[maxHidden];
        bufA = heapA;
        bufB = heapB;
    }

    const double* prev = x;
    double* cur = bufA;

    // Hidden layers with bipolar sigmoid
    for (int l = 0; l < L - 1; l++)
    {
        const int inSize = net.layerSizes[l];
        const int outSize = net.layerSizes[l + 1];
        const double* Wl = net.W + net.wOffset[l];
        const double* bl = net.b + net.bOffset[l];

        for (int k = 0; k < outSize; k++)
        {
            double sum = bl[k];
            const int rowOffset = k * inSize;
            for (int j = 0; j < inSize; j++)
                sum += Wl[rowOffset + j] * prev[j];

            cur[k] = bipolar_sigmoid(sum);
        }

        prev = cur;
        cur = (cur == bufA) ? bufB : bufA;
    }

    // Output layer pre-activation net values
    const int last = L - 1;
    const int inSize = net.layerSizes[last];
    const int outSize = net.layerSizes[L];
    const double* Wl = net.W + net.wOffset[last];
    const double* bl = net.b + net.bOffset[last];

    for (int k = 0; k < outSize; k++)
    {
        double sum = bl[k];
        const int rowOffset = k * inSize;
        for (int j = 0; j < inSize; j++)
            sum += Wl[rowOffset + j] * prev[j];

        outNet[k] = sum;
    }

    delete[] heapA;
    delete[] heapB;
}

int Test_Forward(const double* x, const Network& net, int classCount)
{
    if (net.numLayers <= 0 || !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b)
        return 0;

    const int outSize = net.layerSizes[net.numLayers];
    double stackOut[kMaxStackNeurons];
    double* heapOut = (outSize > kMaxStackNeurons) ? new double[outSize] : nullptr;
    double* outNet = heapOut ? heapOut : stackOut;

    forward_to_last_net(x, net, outNet);

    int result = 0;
    if (classCount == 2)
    {
        result = (outNet[0] > 0.0) ? 0 : 1;
    }
    else
    {
        int bestClass = 0;
        double bestNet = outNet[0];
        for (int k = 1; k < classCount; k++)
        {
            if (outNet[k] > bestNet)
            {
                bestNet = outNet[k];
                bestClass = k;
            }
        }
        result = bestClass;
    }

    delete[] heapOut;
    return result;
}

double Test_Forward_Regression(const double* x, const Network& net)
{
    if (net.numLayers <= 0 || !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b)
        return 0.0;

    double outNet = 0.0;
    forward_to_last_net(x, net, &outNet);
    return bipolar_sigmoid(outNet);
}
