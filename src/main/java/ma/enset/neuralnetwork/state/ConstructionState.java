package ma.enset.neuralnetwork.state;

import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.layer.Layer;

/**
 * Concrete state representing the initial Construction phase of the network.
 * Allows topology definition and observer configuration.
 * Forbids prediction until the network is trained.
 */
public class ConstructionState implements NetworkState {

    @Override
    public void train(NeuralNetwork network) {
        // Transition from Construction to Training
        TrainingState trainingState = new TrainingState();
        network.transitionTo(trainingState);
        // Execute the training process within the new state
        trainingState.executeTrainingWorkflow(network);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException(
                "Prediction rejected: NeuralNetwork is in 'Construction' state. Please train the network first."
        );
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        network.internalAddLayer(layer);
    }

    @Override
    public String getStateName() {
        return "Construction";
    }

    @Override
    public String toString() {
        return getStateName();
    }
}
