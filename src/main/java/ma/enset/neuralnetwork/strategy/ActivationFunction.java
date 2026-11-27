package ma.enset.neuralnetwork.strategy;

/**
 * Strategy interface representing a scalar activation function for an individual neuron.
 * In accordance with the Strategy pattern (GoF), concrete activation strategies can be
 * interchanged dynamically without modifying the Neuron implementation.
 */
public interface ActivationFunction {

    /**
     * Computes the activation value for a given weighted sum input.
     *
     * @param x the weighted sum input S = sum(Xi * Wi)
     * @return the activated output value
     */
    double activate(double x);

    /**
     * Returns the human-readable name of the activation strategy.
     *
     * @return the strategy name
     */
    String getName();
}
