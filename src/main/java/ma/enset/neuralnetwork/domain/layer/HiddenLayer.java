package ma.enset.neuralnetwork.domain.layer;

import ma.enset.neuralnetwork.domain.Neuron;

/**
 * Hidden layer of the neural network.
 * Neurons compute their weighted sums and apply their configured activation strategy.
 */
public class HiddenLayer extends Layer {

    public HiddenLayer(String name) {
        super(name);
    }

    public HiddenLayer() {
        this("HiddenLayer");
    }

    @Override
    public void computeForward() {
        for (Neuron neuron : neurons) {
            neuron.activate();
        }
    }
}
