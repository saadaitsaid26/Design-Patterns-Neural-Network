package ma.enset.neuralnetwork.domain.layer;

import ma.enset.neuralnetwork.domain.Neuron;

import java.util.Objects;

/**
 * Input layer of the neural network.
 * Neurons in this layer receive the external feature vector X = [X0, X1, ...].
 */
public class InputLayer extends Layer {

    public InputLayer(String name) {
        super(name);
    }

    public InputLayer() {
        this("InputLayer");
    }

    /**
     * Injects external inputs into the input neurons.
     *
     * @param inputs external input vector
     * @throws IllegalArgumentException if vector length does not match layer size
     */
    public void setInputs(double[] inputs) {
        Objects.requireNonNull(inputs, "Input vector cannot be null");
        if (inputs.length != neurons.size()) {
            throw new IllegalArgumentException(String.format(
                    "Input dimension mismatch: expected %d values, but received %d",
                    neurons.size(), inputs.length
            ));
        }
        for (int i = 0; i < inputs.length; i++) {
            neurons.get(i).setValue(inputs[i]);
        }
    }

    @Override
    public void computeForward() {
        // Values are already set directly on neurons; no weighted summation on input layer
    }
}
