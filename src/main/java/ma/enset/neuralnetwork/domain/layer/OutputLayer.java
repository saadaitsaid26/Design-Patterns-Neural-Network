package ma.enset.neuralnetwork.domain.layer;

import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.strategy.VectorActivationFunction;

/**
 * Output layer of the neural network.
 * Computes forward activation and produces the final prediction vector Y = [y0, y1, ...].
 * Supports optional vector-level activation (such as SoftMax).
 */
public class OutputLayer extends Layer {

    private VectorActivationFunction vectorActivationFunction;

    public OutputLayer(String name) {
        super(name);
    }

    public OutputLayer() {
        this("OutputLayer");
    }

    public OutputLayer(String name, VectorActivationFunction vectorActivationFunction) {
        super(name);
        this.vectorActivationFunction = vectorActivationFunction;
    }

    @Override
    public void computeForward() {
        if (vectorActivationFunction == null) {
            for (Neuron neuron : neurons) {
                neuron.activate();
            }
        } else {
            // Compute raw weighted sums first
            double[] rawSums = new double[neurons.size()];
            for (int i = 0; i < neurons.size(); i++) {
                rawSums[i] = neurons.get(i).computeWeightedSum();
            }
            // Apply vector normalization (e.g. Softmax)
            double[] probabilities = vectorActivationFunction.activateVector(rawSums);
            for (int i = 0; i < neurons.size(); i++) {
                neurons.get(i).setValue(probabilities[i]);
            }
        }
    }

    /**
     * Extracts the output vector from all neurons in this layer.
     *
     * @return predicted output array
     */
    public double[] getOutputs() {
        double[] outputs = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            outputs[i] = neurons.get(i).getValue();
        }
        return outputs;
    }

    public VectorActivationFunction getVectorActivationFunction() {
        return vectorActivationFunction;
    }

    public void setVectorActivationFunction(VectorActivationFunction vectorActivationFunction) {
        this.vectorActivationFunction = vectorActivationFunction;
    }
}
