package ma.enset.neuralnetwork.strategy;

/**
 * Strategy interface representing a vector-level activation function.
 * SoftMax operates on the entire layer's vector of logits rather than on individual scalar neurons.
 */
public interface VectorActivationFunction {

    /**
     * Activates a vector of raw sums/logits and returns the normalized probability distribution.
     *
     * @param inputs raw weighted sums of the layer
     * @return normalized probabilities summing to 1.0
     */
    double[] activateVector(double[] inputs);

    /**
     * Returns the name of the vector activation strategy.
     *
     * @return strategy name
     */
    String getName();
}
