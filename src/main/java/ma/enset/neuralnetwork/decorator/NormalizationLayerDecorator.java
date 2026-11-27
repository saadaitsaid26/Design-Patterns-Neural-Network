package ma.enset.neuralnetwork.decorator;

import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.Layer;

import java.util.List;

/**
 * Concrete decorator applying layer normalization to a layer's outputs.
 *
 * <p>After the wrapped layer computes its outputs, the decorator standardises them
 * across the layer: {@code z = (x - mean) / (std + epsilon)}. The resulting outputs
 * have approximately zero mean and unit variance, which stabilises downstream layers.</p>
 */
public class NormalizationLayerDecorator extends LayerDecorator {

    public static final double DEFAULT_EPSILON = 1e-8;

    private final double epsilon;

    public NormalizationLayerDecorator(Layer delegate) {
        this(delegate, DEFAULT_EPSILON);
    }

    public NormalizationLayerDecorator(Layer delegate, double epsilon) {
        super(delegate);
        if (Double.isNaN(epsilon) || Double.isInfinite(epsilon) || epsilon <= 0.0) {
            throw new IllegalArgumentException("Normalization epsilon must be a positive finite number");
        }
        this.epsilon = epsilon;
    }

    @Override
    public void computeForward() {
        delegate.computeForward();

        List<Neuron> neurons = delegate.getNeurons();
        if (neurons.isEmpty()) {
            return;
        }

        double mean = 0.0;
        for (Neuron neuron : neurons) {
            mean += neuron.getValue();
        }
        mean /= neurons.size();

        double variance = 0.0;
        for (Neuron neuron : neurons) {
            double diff = neuron.getValue() - mean;
            variance += diff * diff;
        }
        variance /= neurons.size();

        double denominator = Math.sqrt(variance) + epsilon;
        for (Neuron neuron : neurons) {
            neuron.setValue((neuron.getValue() - mean) / denominator);
        }
    }

    public double getEpsilon() {
        return epsilon;
    }
}
