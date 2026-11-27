package ma.enset.neuralnetwork.state;

import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.layer.Layer;

/**
 * State interface in accordance with the GoF State Pattern.
 * Encapsulates state-dependent behavior of the {@link NeuralNetwork}.
 */
public interface NetworkState {

    /**
     * Executes or initiates training on the neural network.
     *
     * @param network the context neural network
     */
    void train(NeuralNetwork network);

    /**
     * Executes prediction given an input vector.
     *
     * @param network the context neural network
     * @param input the input feature vector
     * @return the predicted output vector
     * @throws IllegalStateException if the network is not in the Trained state
     */
    double[] predict(NeuralNetwork network, double[] input);

    /**
     * Adds a layer to the network if permitted in this state.
     *
     * @param network the context neural network
     * @param layer the layer to add
     * @throws IllegalStateException if topology changes are not permitted in this state
     */
    void addLayer(NeuralNetwork network, Layer layer);

    /**
     * Returns the name of the state.
     *
     * @return state name
     */
    String getStateName();
}
