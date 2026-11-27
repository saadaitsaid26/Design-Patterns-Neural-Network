package ma.enset.neuralnetwork.domain.layer;

import ma.enset.neuralnetwork.domain.Neuron;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Abstract base class for a neural network layer.
 */
public abstract class Layer {

    protected final String name;
    protected final List<Neuron> neurons = new ArrayList<>();

    public Layer(String name) {
        this.name = Objects.requireNonNull(name, "Layer name cannot be null");
        if (name.isBlank()) {
            throw new IllegalArgumentException("Layer name cannot be blank");
        }
    }

    public void addNeuron(Neuron neuron) {
        Objects.requireNonNull(neuron, "Neuron cannot be null");
        neurons.add(neuron);
    }

    public List<Neuron> getNeurons() {
        return Collections.unmodifiableList(neurons);
    }

    public int size() {
        return neurons.size();
    }

    public String getName() {
        return name;
    }

    /**
     * Executes the forward pass computation for all neurons in this layer.
     */
    public abstract void computeForward();

    @Override
    public String toString() {
        return String.format("%s[name='%s', neurons=%d]", getClass().getSimpleName(), name, neurons.size());
    }
}
