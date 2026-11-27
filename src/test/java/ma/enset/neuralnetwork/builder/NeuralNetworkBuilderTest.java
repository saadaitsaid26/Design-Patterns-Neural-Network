package ma.enset.neuralnetwork.builder;

import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.ReLUActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Builder - Construction Fluide de Réseaux")
class NeuralNetworkBuilderTest {

    @Test
    @DisplayName("Construction d'une architecture arbitraire 4-8-4-2")
    void testCustomTopology4842() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-4-8-4-2")
                .addInputLayer(4)
                .addHiddenLayer(8, new ReLUActivation())
                .addHiddenLayer(4, new SigmoidActivation())
                .addOutputLayer(2, new IdentityActivation())
                .withDeterministicWeights(123L)
                .build();

        assertThat(network.getLayers()).hasSize(4);
        // Neurons: 4 + 8 + 4 + 2 = 18
        assertThat(network.getNeuronCount()).isEqualTo(18);
        // Connections: 4*8 + 8*4 + 4*2 = 32 + 32 + 8 = 72
        assertThat(network.getConnectionCount()).isEqualTo(72);
    }

    @Test
    @DisplayName("Construction d'un petit réseau 2-4-1")
    void testCustomTopology241() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-2-4-1")
                .addInputLayer(2)
                .addHiddenLayer(4, new SigmoidActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .withConstantWeights(0.4)
                .build();

        assertThat(network.getLayers()).hasSize(3);
        // Neurons: 2 + 4 + 1 = 7
        assertThat(network.getNeuronCount()).isEqualTo(7);
        // Connections: 2*4 + 4*1 = 8 + 4 = 12
        assertThat(network.getConnectionCount()).isEqualTo(12);
    }

    @Test
    @DisplayName("Initialisation par défaut des biais à zéro")
    void testDefaultBiasIsZero() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-ZERO-BIAS")
                .addInputLayer(2)
                .addHiddenLayer(3, new SigmoidActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .withConstantWeights(0.5)
                .build();

        assertThat(allBiases(network)).containsOnly(0.0);
    }

    @Test
    @DisplayName("Initialisation d'un biais constant sur tous les neurones")
    void testConstantBiasInitialization() {
        NeuralNetwork network = new NeuralNetworkBuilder("NN-CONSTANT-BIAS")
                .addInputLayer(2)
                .addHiddenLayer(3, new IdentityActivation())
                .addOutputLayer(1, new IdentityActivation())
                .withConstantWeights(0.5)
                .withConstantBias(0.25)
                .build();

        assertThat(allBiases(network)).containsOnly(0.25);
    }

    @Test
    @DisplayName("Initialisation pseudo-aléatoire déterministe des biais dans [-1, 1]")
    void testDeterministicBiasInitialization() {
        NeuralNetwork first = new NeuralNetworkBuilder("NN-BIAS-A")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withDeterministicWeights(7L)
                .withDeterministicBiases(7L)
                .build();

        NeuralNetwork second = new NeuralNetworkBuilder("NN-BIAS-B")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation())
                .addOutputLayer(2, new SigmoidActivation())
                .withDeterministicWeights(7L)
                .withDeterministicBiases(7L)
                .build();

        assertThat(allBiases(first)).containsExactlyElementsOf(allBiases(second));
        assertThat(allBiases(first)).anyMatch(bias -> bias != 0.0);
        assertThat(allBiases(first)).allMatch(bias -> bias >= -1.0 && bias <= 1.0);
    }

    @Test
    @DisplayName("Rejet d'une topologie sans couche de sortie")
    void testMissingOutputLayerRejected() {
        NeuralNetworkBuilder builder = new NeuralNetworkBuilder("INVALID-NN")
                .addInputLayer(3)
                .addHiddenLayer(5, new SigmoidActivation());

        assertThatThrownBy(builder::build)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Output layer");
    }

    @Test
    @DisplayName("Rejet d'une taille de couche invalide <= 0")
    void testInvalidLayerSizeRejected() {
        NeuralNetworkBuilder builder = new NeuralNetworkBuilder("INVALID-NN");

        assertThatThrownBy(() -> builder.addInputLayer(0))
                .isInstanceOf(IllegalArgumentException.class);

        builder.addInputLayer(3);

        assertThatThrownBy(() -> builder.addHiddenLayer(-2, new SigmoidActivation()))
                .isInstanceOf(IllegalArgumentException.class);
    }

    private static List<Double> allBiases(NeuralNetwork network) {
        return network.getLayers().stream()
                .flatMap(layer -> layer.getNeurons().stream())
                .map(Neuron::getBias)
                .toList();
    }
}
