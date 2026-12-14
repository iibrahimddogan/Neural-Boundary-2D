#include "Process.h"
#include <cmath>
#include <cstdlib>

constexpr int kMaxStackNeurons = 512;

inline double bipolar_sigmoid(double net)
{
    if (net > 16.0)  return  1.0;
    if (net < -16.0) return -1.0;

    return 2.0 / (1.0 + std::exp(-net)) - 1.0;
}

inline double bipolar_sigmoid_der(double fnet)
{
    return 0.5 * (1.0 - fnet * fnet);
}


void Z_Score_Parameters(const double* data, int numSample, int inputDim, double* mean, double* sigma)
{
    if (numSample <= 0 || inputDim <= 0)
        return;

    for (int target = 0; target < inputDim; target++) {
        mean[target] = 0.0;
        sigma[target] = 0.0;
    }

    for (int i = 0; i < numSample; i++) {
        for (int j = 0; j < inputDim; j++) {
            mean[j] += data[i * inputDim + j];
        }
    }

    for (int i = 0; i < inputDim; i++) {
        mean[i] /= numSample;
    }

    for (int i = 0; i < numSample; i++) {
        for (int j = 0; j < inputDim; j++) {
            double diff = data[i * inputDim + j] - mean[j];
            sigma[j] += diff * diff;
        }
    }

    for (int i = 0; i < inputDim; i++) {
        sigma[i] = std::sqrt(sigma[i] / numSample);
        if (sigma[i] < 1e-8) {
            sigma[i] = 1.0;
        }
    }
}

void normalize_samples(const double* data, int numSample, int inputDim, const double* mean, const double* sigma, double* normalized)
{
    for (int i = 0; i < numSample; i++) {
        for (int j = 0; j < inputDim; j++) {
            normalized[i * inputDim + j] = (data[i * inputDim + j] - mean[j]) / sigma[j];
        }
    }
}

int build_class_mapping(const int* targets, int numSample, int* labelToIndex, int* indexToLabel)
{
    bool used[9] = { false };

    for (int i = 0; i < 9; i++)
        labelToIndex[i] = -1;

    for (int i = 0; i < numSample; i++) {
        const int label = targets[i];
        used[label] = true;
    }

    int classCount = 0;

    for (int label = 0; label < 9; label++) {
        if (used[label]) {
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
    net.layerSizes[net.numLayers] = outputDim;

    for (int i = 0; i < numHiddenLayers; i++) {
        net.layerSizes[i + 1] = hiddenSizes[i];
    }

    net.wOffset = new int[net.numLayers];
    net.bOffset = new int[net.numLayers];
    net.totalWeights = 0;
    net.totalBiases = 0;

    for (int i = 0; i < net.numLayers; i++) {
        const int inSize = net.layerSizes[i];
        const int outSize = net.layerSizes[i + 1];
        net.wOffset[i] = net.totalWeights;
        net.bOffset[i] = net.totalBiases;
        net.totalWeights += outSize * inSize;
        net.totalBiases += outSize;
    }

    net.W = new double[net.totalWeights]();
    net.b = new double[net.totalBiases]();

    return net;
}

void init_network_random(Network& net)
{
    if (net.numLayers <= 0 || !net.W || !net.b)
        return;

    for (int i = 0; i < net.totalWeights; i++)
        net.W[i] = static_cast<double>(std::rand()) / RAND_MAX - 0.5;

    for (int i = 0; i < net.totalBiases; i++)
        net.b[i] = static_cast<double>(std::rand()) / RAND_MAX - 0.5;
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

double* train_fcn(const double* samples, const int* targets, int numSample, Network& net, int classCount,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError)
{
    if (numSample <= 0 || !samples || !targets || classCount < 2 || net.numLayers <= 0 ||
        !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b || maxEpoch <= 0)
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    const int numLayers = net.numLayers;
    const int inputDim = net.layerSizes[0];
    const int outputDim = net.layerSizes[numLayers];

    double* errorHistory = new double[maxEpoch];
    double* outputs = new double[net.totalBiases]();
    double* gradients = new double[net.totalBiases]();
    double* prev_dW = new double[net.totalWeights]();
    double* prev_db = new double[net.totalBiases]();

    int epoch = 0;
    double totalError = 0.0;

    do
    {
        totalError = 0.0;

        for (int step = 0; step < numSample; step++)
        {
            // 1. Forward pass (tek katman: l=0, cok katman: l=0..numLayers-1)
            for (int l = 0; l < numLayers; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const int wBase = net.wOffset[l];
                const int bBase = net.bOffset[l];
                const int prevBase = (l > 0) ? net.bOffset[l - 1] : 0;

                for (int k = 0; k < outSize; k++)
                {
                    double netSum = net.b[bBase + k];
                    for (int j = 0; j < inSize; j++)
                    {
                        double xj;
                        if (l == 0) {
                            xj = samples[step * inputDim + j];
                        } else {
                            xj = outputs[prevBase + j];
                        }
                        netSum += net.W[wBase + k * inSize + j] * xj;
                    }

                    outputs[bBase + k] = bipolar_sigmoid(netSum);
                }
            }

            // 2. Output layer error and gradient: delta_k = (d_k - o_k) * f'(net_k)
            const int last = numLayers - 1;
            const int lastBase = net.bOffset[last];

            for (int k = 0; k < outputDim; k++)
            {
                double target = 0.0;
                if (classCount == 2)
                    target = (targets[step] == 0) ? 1.0 : -1.0;
                else
                    target = (targets[step] == k) ? 1.0 : -1.0;

                const double out = outputs[lastBase + k];
                const double err = target - out;
                gradients[lastBase + k] = err * bipolar_sigmoid_der(out);
                totalError += 0.5 * err * err;
            }

            // 3. Backpropagation for hidden layers (numLayers == 1 iken otomatik atlanir)
            for (int l = last - 1; l >= 0; l--)
            {
                const int curSize = net.layerSizes[l + 1];
                const int nextSize = net.layerSizes[l + 2];
                const int curBase = net.bOffset[l];
                const int nextBase = net.bOffset[l + 1];
                const int nextWBase = net.wOffset[l + 1];

                for (int j = 0; j < curSize; j++)
                {
                    double weightedSum = 0.0;
                    for (int k = 0; k < nextSize; k++)
                        weightedSum += gradients[nextBase + k] * net.W[nextWBase + k * curSize + j];

                    gradients[curBase + j] = weightedSum * bipolar_sigmoid_der(outputs[curBase + j]);
                }
            }

            // 4. Weight and bias updates with momentum:
            //    dW(t) = learningRate * gradient * x + momentum * dW(t-1)
            for (int l = 0; l < numLayers; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const int wBase = net.wOffset[l];
                const int bBase = net.bOffset[l];
                const int prevBase = (l > 0) ? net.bOffset[l - 1] : 0;

                for (int k = 0; k < outSize; k++)
                {
                    const double lrGrad = learningRate * gradients[bBase + k];

                    for (int j = 0; j < inSize; j++)
                    {
                        const int wIdx = wBase + k * inSize + j;
                        double xj;
                        if (l == 0) {
                            xj = samples[step * inputDim + j];
                        } else {
                            xj = outputs[prevBase + j];
                        }
                        const double dW = lrGrad * xj + momentum * prev_dW[wIdx];
                        net.W[wIdx] += dW;
                        prev_dW[wIdx] = dW;
                    }

                    const int bIdx = bBase + k;
                    const double db = lrGrad + momentum * prev_db[bIdx];
                    net.b[bIdx] += db;
                    prev_db[bIdx] = db;
                }
            }
        }

        errorHistory[epoch] = totalError;
        epoch++;

        if (!std::isfinite(totalError))
            break;

    } while (totalError > minError && epoch < maxEpoch);

    delete[] outputs;
    delete[] gradients;
    delete[] prev_dW;
    delete[] prev_db;

    if (outEpoch) *outEpoch = epoch;
    if (outTotalError) *outTotalError = totalError;

    return errorHistory;
}

double* train_regression_fcn(const double* samples, const double* targets, int numSample, Network& net,
double learningRate, double momentum, double minError, int maxEpoch, int* outEpoch, double* outTotalError)
{
    if (numSample <= 0 || !samples || !targets || net.numLayers <= 0 ||
        !net.layerSizes || !net.wOffset || !net.bOffset || !net.W || !net.b ||
        net.layerSizes[net.numLayers] != 1 || maxEpoch <= 0)
    {
        if (outEpoch) *outEpoch = 0;
        if (outTotalError) *outTotalError = 0.0;
        return nullptr;
    }

    const int numLayers = net.numLayers;
    const int inputDim = net.layerSizes[0];

    double* errorHistory = new double[maxEpoch];
    double* outputs = new double[net.totalBiases]();
    double* gradients = new double[net.totalBiases]();
    double* prev_dW = new double[net.totalWeights]();
    double* prev_db = new double[net.totalBiases]();

    int epoch = 0;
    double totalError = 0.0;

    do
    {
        totalError = 0.0;

        for (int step = 0; step < numSample; step++)
        {
            // 1. Forward pass (gizli katmanlar bipolar_sigmoid, cikis katmani lineer)
            for (int l = 0; l < numLayers; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const int wBase = net.wOffset[l];
                const int bBase = net.bOffset[l];
                const int prevBase = (l > 0) ? net.bOffset[l - 1] : 0;

                for (int k = 0; k < outSize; k++)
                {
                    double netSum = net.b[bBase + k];
                    for (int j = 0; j < inSize; j++)
                    {
                        double xj;
                        if (l == 0) {
                            xj = samples[step * inputDim + j];
                        } else {
                            xj = outputs[prevBase + j];
                        }
                        netSum += net.W[wBase + k * inSize + j] * xj;
                    }

                    if (l == numLayers - 1)
                        outputs[bBase + k] = netSum;
                    else
                        outputs[bBase + k] = bipolar_sigmoid(netSum);
                }
            }

            // 2. Output layer error and gradient (lineer cikista f'(net) = 1.0)
            const int last = numLayers - 1;
            const int lastBase = net.bOffset[last];
            const double err = targets[step] - outputs[lastBase];
            gradients[lastBase] = err;
            totalError += 0.5 * err * err;

            // 3. Backpropagation for hidden layers (tek katmanli lineer regresyonda atlanir)
            for (int l = last - 1; l >= 0; l--)
            {
                const int curSize = net.layerSizes[l + 1];
                const int nextSize = net.layerSizes[l + 2];
                const int curBase = net.bOffset[l];
                const int nextBase = net.bOffset[l + 1];
                const int nextWBase = net.wOffset[l + 1];

                for (int j = 0; j < curSize; j++)
                {
                    double weightedSum = 0.0;
                    for (int k = 0; k < nextSize; k++)
                        weightedSum += gradients[nextBase + k] * net.W[nextWBase + k * curSize + j];

                    gradients[curBase + j] = weightedSum * bipolar_sigmoid_der(outputs[curBase + j]);
                }
            }

            // 4. Weight and bias updates with momentum
            for (int l = 0; l < numLayers; l++)
            {
                const int inSize = net.layerSizes[l];
                const int outSize = net.layerSizes[l + 1];
                const int wBase = net.wOffset[l];
                const int bBase = net.bOffset[l];
                const int prevBase = (l > 0) ? net.bOffset[l - 1] : 0;

                for (int k = 0; k < outSize; k++)
                {
                    const double lrGrad = learningRate * gradients[bBase + k];

                    for (int j = 0; j < inSize; j++)
                    {
                        const int wIdx = wBase + k * inSize + j;
                        double xj;
                        if (l == 0) {
                            xj = samples[step * inputDim + j];
                        } else {
                            xj = outputs[prevBase + j];
                        }
                        const double dW = lrGrad * xj + momentum * prev_dW[wIdx];
                        net.W[wIdx] += dW;
                        prev_dW[wIdx] = dW;
                    }

                    const int bIdx = bBase + k;
                    const double db = lrGrad + momentum * prev_db[bIdx];
                    net.b[bIdx] += db;
                    prev_db[bIdx] = db;
                }
            }
        }

        errorHistory[epoch] = totalError;
        epoch++;

        if (!std::isfinite(totalError))
            break;

    } while (totalError > minError && epoch < maxEpoch);

    delete[] outputs;
    delete[] gradients;
    delete[] prev_dW;
    delete[] prev_db;

    if (outEpoch) *outEpoch = epoch;
    if (outTotalError) *outTotalError = totalError;

    return errorHistory;
}

static void forward_to_last_net(const double* x, const Network& net, double* outNet)
{
    const int numLayers = net.numLayers;

    int maxHidden = 0;
    for (int l = 1; l < numLayers; l++)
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
    for (int l = 0; l < numLayers - 1; l++)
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
    const int last = numLayers - 1;
    const int inSize = net.layerSizes[last];
    const int outSize = net.layerSizes[numLayers];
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
    return outNet;
}
