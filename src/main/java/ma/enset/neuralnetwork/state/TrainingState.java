package ma.enset.neuralnetwork.state;

import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.layer.Layer;

/**
 * Concrete state representing an active Training phase of the network.
 * Forbids structural changes and prediction during training.
 * Automatically transitions to {@link TrainedState} upon successful training workflow completion.
 */
public class TrainingState implements NetworkState {

    @Override
    public void train(NeuralNetwork network) {
        // Already in training; execute the workflow
        executeTrainingWorkflow(network);
    }

    /**
     * Executes the lifecycle training routine.
     * Validates topology integrity, verifies connection consistency, and transitions to Trained.
     *
     * @param network the context neural network
     */
    public void executeTrainingWorkflow(NeuralNetwork network) {
        if (network.getLayers().size() < 2) {
            throw new IllegalStateException("Cannot train a network with fewer than 2 layers");
        }
        if (network.getConnectionCount() == 0) {
            throw new IllegalStateException("Cannot train a network with no connections");
        }

        // Simulate training execution / weight convergence verification
        try {
            Thread.sleep(10); // Brief simulation delay
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }

        // Transition from Training to Trained
        network.transitionTo(new TrainedState());
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException(
                "Prediction rejected: NeuralNetwork is currently in 'Training' state. Prediction unavailable until trained."
        );
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw new IllegalStateException("Cannot add layers while network is in 'Training' state.");
    }

    @Override
    public String getStateName() {
        return "Training";
    }

    @Override
    public String toString() {
        return getStateName();
    }
}
