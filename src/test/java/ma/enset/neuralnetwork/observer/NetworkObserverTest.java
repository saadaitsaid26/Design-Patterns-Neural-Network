package ma.enset.neuralnetwork.observer;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.domain.NeuralNetwork;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicInteger;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Observer - Notifications de Changement d'État")
class NetworkObserverTest {

    @Test
    @DisplayName("L'enregistrement d'un observateur lui permet de recevoir les notifications de transition")
    void testObserverRegistrationAndNotifications() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);
        DashboardObserver dashboard = new DashboardObserver("TEST-DASHBOARD");
        network.addObserver(dashboard);

        assertThat(dashboard.getHistory()).isEmpty();

        // Train the network
        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
        }

        // Expected 2 transitions: Construction -> Training, then Training -> Trained
        assertThat(dashboard.getHistory()).hasSize(2);

        NetworkStateChangedEvent event1 = dashboard.getHistory().get(0);
        assertThat(event1.networkId()).isEqualTo(network.getId());
        assertThat(event1.previousState()).isEqualTo("Construction");
        assertThat(event1.newState()).isEqualTo("Training");
        assertThat(event1.neuronCount()).isEqualTo(10);
        assertThat(event1.connectionCount()).isEqualTo(25);

        NetworkStateChangedEvent event2 = dashboard.getHistory().get(1);
        assertThat(event2.networkId()).isEqualTo(network.getId());
        assertThat(event2.previousState()).isEqualTo("Training");
        assertThat(event2.newState()).isEqualTo("Trained");
    }

    @Test
    @DisplayName("La désinscription d'un observateur stoppe la réception des notifications")
    void testObserverRemoval() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);
        DashboardObserver dashboard = new DashboardObserver("REMOVED-DASHBOARD");
        network.addObserver(dashboard);

        // Remove observer
        network.removeObserver(dashboard);

        try (var ignored = SecurityContext.runAs("trainer", Role.TRAINER)) {
            network.train();
        }

        // Must still be empty
        assertThat(dashboard.getHistory()).isEmpty();
    }

    @Test
    @DisplayName("Aucune notification n'est émise pour une transition vers le même état")
    void testNoNotificationForIdenticalState() {
        NeuralNetwork network = NeuralNetworkBuilder.buildReference352(42L);
        AtomicInteger notificationCount = new AtomicInteger(0);
        network.addObserver(event -> notificationCount.incrementAndGet());

        // Attempt transition to current state
        network.transitionTo(network.getCurrentState());
        assertThat(notificationCount.get()).isEqualTo(0);
    }
}
