package ma.enset.neuralnetwork.decorator;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.HiddenLayer;
import ma.enset.neuralnetwork.domain.layer.InputLayer;
import ma.enset.neuralnetwork.domain.layer.Layer;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Decorator - Fonctionnalités Dynamiques des Couches")
class LayerDecoratorTest {

    @Test
    @DisplayName("Le décorateur de logging délègue la structure et journalise les sorties")
    void testLoggingDecoratorDelegatesAndRecordsOutputs() {
        InputLayer inputLayer = inputLayerWithValues(1.0, 2.0);
        List<String> captured = new ArrayList<>();
        LoggingLayerDecorator decorator = new LoggingLayerDecorator(inputLayer, captured::add);

        assertThat(decorator.size()).isEqualTo(2);
        assertThat(decorator.getName()).isEqualTo("inputs");
        assertThat(decorator.getNeurons()).hasSize(2);

        decorator.computeForward();

        assertThat(captured).hasSize(1);
        assertThat(captured.get(0))
                .contains("Layer 'inputs' outputs")
                .contains("i1=1.000000")
                .contains("i2=2.000000");
        assertThat(decorator.getHistory()).containsExactlyElementsOf(captured);
        assertThat(decorator.getLastLog()).isEqualTo(captured.get(0));
    }

    @Test
    @DisplayName("Le décorateur de dropout désactive et remet à l'échelle les sorties")
    void testDropoutDecoratorZeroesAndScalesOutputs() {
        InputLayer inputLayer = inputLayerWithValues(fill(100, 1.0));
        DropoutLayerDecorator decorator = new DropoutLayerDecorator(inputLayer, 0.5, 42L);

        decorator.computeForward();

        List<Double> values = valuesOf(decorator);
        long dropped = values.stream().filter(value -> value == 0.0).count();
        assertThat(dropped).isBetween(1L, 99L);
        assertThat(values).allMatch(value -> value == 0.0 || Math.abs(value - 2.0) < 1e-9);

        // Inference mode: dropout is bypassed
        decorator.setTraining(false);
        inputLayer.setInputs(fill(100, 1.0));
        decorator.computeForward();
        assertThat(valuesOf(decorator)).allMatch(value -> Math.abs(value - 1.0) < 1e-9);
    }

    @Test
    @DisplayName("Le décorateur de normalisation produit une moyenne nulle et une variance unitaire")
    void testNormalizationDecoratorStandardizesOutputs() {
        InputLayer inputLayer = inputLayerWithValues(1.0, 2.0, 3.0, 4.0, 5.0);
        NormalizationLayerDecorator decorator = new NormalizationLayerDecorator(inputLayer);

        decorator.computeForward();

        List<Double> values = valuesOf(decorator);
        double mean = values.stream().mapToDouble(Double::doubleValue).average().orElseThrow();
        double variance = values.stream()
                .mapToDouble(value -> (value - mean) * (value - mean))
                .average()
                .orElseThrow();

        assertThat(mean).isCloseTo(0.0, within(1e-6));
        assertThat(variance).isCloseTo(1.0, within(1e-4));
    }

    @Test
    @DisplayName("Les décorateurs peuvent être empilés et désimbriqués")
    void testDecoratorStackAndUnwrap() {
        InputLayer inputLayer = inputLayerWithValues(1.0, 2.0, 3.0);
        List<String> captured = new ArrayList<>();

        Layer decorated = new LoggingLayerDecorator(
                new NormalizationLayerDecorator(inputLayer),
                captured::add
        );

        assertThat(decorated).isInstanceOf(LoggingLayerDecorator.class);
        assertThat(((LayerDecorator) decorated).unwrap()).isSameAs(inputLayer);
        assertThat(decorated.size()).isEqualTo(3);

        decorated.computeForward();
        assertThat(captured).hasSize(1);
    }

    @Test
    @DisplayName("Un réseau peut décorer dynamiquement une couche puis prédire normalement")
    void testDynamicDecorationOnNeuralNetwork() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-DECORATED")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withConstantWeights(0.5)
                .withZeroBiases()
                .build();

        List<String> captured = new ArrayList<>();
        network.decorateLayer(1, layer -> new LoggingLayerDecorator(
                new NormalizationLayerDecorator(layer),
                captured::add
        ));

        assertThat(network.getLayers().get(1)).isInstanceOf(LoggingLayerDecorator.class);
        assertThat(((LayerDecorator) network.getLayers().get(1)).unwrap())
                .isInstanceOf(HiddenLayer.class);

        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
        }

        double[] output;
        try (var ignored = SecurityContext.runAs("user", Role.USER)) {
            output = network.predict(new double[]{1.0, 1.0, 1.0});
        }

        assertThat(output).hasSize(2);
        assertThat(captured).hasSize(1);
        assertThat(captured.get(0)).contains("Layer 'Hidden Layer 1' outputs");
    }

    @Test
    @DisplayName("Validation des paramètres des décorateurs")
    void testDecoratorParameterValidation() {
        InputLayer inputLayer = inputLayerWithValues(1.0);

        assertThatThrownBy(() -> new DropoutLayerDecorator(inputLayer, 1.0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("Dropout rate");
        assertThatThrownBy(() -> new DropoutLayerDecorator(inputLayer, -0.1))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("Dropout rate");
        assertThatThrownBy(() -> new NormalizationLayerDecorator(inputLayer, 0.0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("epsilon");
    }

    private static InputLayer inputLayerWithValues(double... values) {
        InputLayer layer = new InputLayer("inputs");
        for (int i = 0; i < values.length; i++) {
            Neuron neuron = new Neuron("i" + (i + 1), new IdentityActivation());
            layer.addNeuron(neuron);
        }
        layer.setInputs(values);
        return layer;
    }

    private static double[] fill(int size, double value) {
        double[] values = new double[size];
        java.util.Arrays.fill(values, value);
        return values;
    }

    private static List<Double> valuesOf(Layer layer) {
        return layer.getNeurons().stream().map(Neuron::getValue).toList();
    }
}
