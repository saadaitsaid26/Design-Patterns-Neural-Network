package ma.enset.neuralnetwork.observer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Concrete observer simulating a live monitoring dashboard.
 * Logs transitions to the console, records history, and exposes statistical summaries.
 */
public class DashboardObserver implements NetworkObserver {

    private final String dashboardId;
    private final List<NetworkStateChangedEvent> history = new ArrayList<>();

    public DashboardObserver(String dashboardId) {
        this.dashboardId = Objects.requireNonNull(dashboardId, "dashboardId cannot be null");
    }

    public DashboardObserver() {
        this("DEFAULT-DASHBOARD");
    }

    @Override
    public synchronized void onStateChanged(NetworkStateChangedEvent event) {
        Objects.requireNonNull(event, "Event cannot be null");
        history.add(event);
        System.out.printf(
                "[%s] >>> NOTIFICATION: Network '%s' transitioned [%s -> %s] (Neurons: %d, Connections: %d)%n",
                dashboardId,
                event.networkId(),
                event.previousState(),
                event.newState(),
                event.neuronCount(),
                event.connectionCount()
        );
    }

    public synchronized List<NetworkStateChangedEvent> getHistory() {
        return Collections.unmodifiableList(new ArrayList<>(history));
    }

    public synchronized NetworkStateChangedEvent getLastEvent() {
        if (history.isEmpty()) {
            return null;
        }
        return history.get(history.size() - 1);
    }

    public synchronized void clearHistory() {
        history.clear();
    }

    public String getDashboardId() {
        return dashboardId;
    }
}
