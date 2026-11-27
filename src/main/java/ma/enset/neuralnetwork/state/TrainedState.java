package ma.enset.neuralnetwork.state;

import ma.enset.neuralnetwork.decorator.LayerDecorator;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.layer.InputLayer;
import ma.enset.neuralnetwork.domain.layer.Layer;
import ma.enset.neuralnetwork.domain.layer.OutputLayer;

import java.util.List;
import java.util.Objects;

/**
 * Concrete state representing an operational, trained neural network.
 * In this state, {@link #predict(NeuralNetwork, double[])} is fully permitted and computes forward propagation.
 * Retraining is also supported via {@link #train(NeuralNetwork)}.
 */
public class TrainedState implements NetworkState {

    @Override
    public void train(NeuralNetwork network) {
        // Retraining supported: Trained -> Training -> Trained
        TrainingState trainingState = new TrainingState();
        network.transitionTo(trainingState);
        trainingState.executeTrainingWorkflow(network);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        Objects.requireNonNull(input, "Prediction input vector cannot be null");

        List<Layer> layers = network.getLayers();
        if (layers.isEmpty()) {
            throw new IllegalStateException("Neural network has no layers");
        }

        // Decorators may wrap the first and last layers; validate and use the
        // innermost concrete layer for input injection and output extraction.
        Layer firstLayer = unwrap(layers.get(0));
        if (!(firstLayer instanceof InputLayer inputLayer)) {
            throw new IllegalStateException("First layer must be an InputLayer");
        }

        Layer lastLayer = unwrap(layers.get(layers.size() - 1));
        if (!(lastLayer instanceof OutputLayer outputLayer)) {
            throw new IllegalStateException("Last layer must be an OutputLayer");
        }

        // 1. Invalidate or validate input dimension
        if (input.length != inputLayer.size()) {
            throw new IllegalArgumentException(String.format(
                    "Input dimension mismatch: expected %d values, but received %d",
                    inputLayer.size(), input.length
            ));
        }

        // 2. Set inputs into the input layer
        inputLayer.setInputs(input);

        // 3. Propagate forward layer by layer (decorators on the input layer are
        //    also invoked so their behaviour applies to the injected features)
        layers.get(0).computeForward();
        for (int i = 1; i < layers.size(); i++) {
            layers.get(i).computeForward();
        }

        // 4. Extract and return output vector
        return outputLayer.getOutputs();
    }

    private static Layer unwrap(Layer layer) {
        Layer current = layer;
        while (current instanceof LayerDecorator decorator) {
            current = decorator.getDelegate();
        }
        return current;
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw new IllegalStateException("Cannot add layers to an already 'Trained' network. Reconstruct or reset first.");
    }

    @Override
    public String getStateName() {
        return "Trained";
    }

    @Override
    public String toString() {
        return getStateName();
    }
}
