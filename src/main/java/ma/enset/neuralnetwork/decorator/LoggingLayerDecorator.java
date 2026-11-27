package ma.enset.neuralnetwork.decorator;

import ma.enset.neuralnetwork.domain.layer.Layer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.stream.Collectors;

/**
 * Concrete decorator that logs the output values of a layer after each forward pass.
 *
 * <p>Log entries are both sent to a configurable {@link Consumer} (stdout by default)
 * and retained in an in-memory history for inspection and testing.</p>
 */
public class LoggingLayerDecorator extends LayerDecorator {

    private final Consumer<String> sink;
    private final List<String> history = Collections.synchronizedList(new ArrayList<>());

    public LoggingLayerDecorator(Layer delegate) {
        this(delegate, System.out::println);
    }

    public LoggingLayerDecorator(Layer delegate, Consumer<String> sink) {
        super(delegate);
        this.sink = Objects.requireNonNull(sink, "Log sink cannot be null");
    }

    @Override
    public void computeForward() {
        delegate.computeForward();

        String outputs = delegate.getNeurons().stream()
                .map(neuron -> String.format("%s=%.6f", neuron.getId(), neuron.getValue()))
                .collect(Collectors.joining(", "));
        String entry = String.format("[DECORATOR][LOG] Layer '%s' outputs: [%s]",
                delegate.getName(), outputs);

        history.add(entry);
        sink.accept(entry);
    }

    /**
     * @return an unmodifiable snapshot of all recorded log entries
     */
    public List<String> getHistory() {
        synchronized (history) {
            return List.copyOf(history);
        }
    }

    /**
     * @return the most recent log entry, or {@code null} if no forward pass occurred
     */
    public String getLastLog() {
        synchronized (history) {
            return history.isEmpty() ? null : history.get(history.size() - 1);
        }
    }
}
