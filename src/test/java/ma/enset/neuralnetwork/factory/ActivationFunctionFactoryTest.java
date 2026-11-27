package ma.enset.neuralnetwork.factory;

import ma.enset.neuralnetwork.adapter.LegacyActivationAdapter;
import ma.enset.neuralnetwork.strategy.ActivationFunction;
import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.ReLUActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Factory - Fabrique des Fonctions d'Activation")
class ActivationFunctionFactoryTest {

    @Test
    @DisplayName("Création par énumération ActivationType")
    void testCreationByEnumType() {
        ActivationFunction sigmoid = ActivationFunctionFactory.get(ActivationType.SIGMOID);
        assertThat(sigmoid).isInstanceOf(SigmoidActivation.class);

        ActivationFunction identity = ActivationFunctionFactory.get(ActivationType.IDENTITY);
        assertThat(identity).isInstanceOf(IdentityActivation.class);

        ActivationFunction relu = ActivationFunctionFactory.get(ActivationType.RELU);
        assertThat(relu).isInstanceOf(ReLUActivation.class);

        ActivationFunction legacy = ActivationFunctionFactory.get(ActivationType.LEGACY_ADAPTED);
        assertThat(legacy).isInstanceOf(LegacyActivationAdapter.class);
    }

    @Test
    @DisplayName("Résolution par nom de chaîne (insensible à la casse avec alias)")
    void testResolutionByName() {
        assertThat(ActivationFunctionFactory.get("sigmoid")).isInstanceOf(SigmoidActivation.class);
        assertThat(ActivationFunctionFactory.get("SIGMOIDE")).isInstanceOf(SigmoidActivation.class);
        assertThat(ActivationFunctionFactory.get("relu")).isInstanceOf(ReLUActivation.class);
        assertThat(ActivationFunctionFactory.get("identity")).isInstanceOf(IdentityActivation.class);
        assertThat(ActivationFunctionFactory.get("legacy")).isInstanceOf(LegacyActivationAdapter.class);
    }

    @Test
    @DisplayName("Rejet d'un nom d'activation inconnu")
    void testUnknownActivationName() {
        assertThatThrownBy(() -> ActivationFunctionFactory.get("UNKNOWN_ACTIVATION"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("No activation function registered");
    }
}
