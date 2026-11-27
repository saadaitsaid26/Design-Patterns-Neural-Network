package ma.enset.neuralnetwork.observer;

/**
 * Observer interface in accordance with the GoF Observer Pattern.
 * Receives notifications whenever the neural network undergoes a state transition.
 */
public interface NetworkObserver {

    /**
     * Callback invoked when a neural network transitions to a new state.
     *
     * @param event the event payload containing transition details and topology statistics
     */
    void onStateChanged(NetworkStateChangedEvent event);
}
