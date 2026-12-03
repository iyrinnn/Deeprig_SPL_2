import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  BarChart3,
  Check,
  ChevronDown,
  Database,
  FlaskConical,
  Layers3,
  Play,
  Square,
  Timer,
  TriangleAlert,
} from "lucide-react";
import "./styles.css";

const DEFAULT_MODELS = ["mobilenet_v3", "efficientnet_b0"];
const ACTIVE = ["queued", "running", "cancelling"];
const SIDES = ["a", "b"];
const number = new Intl.NumberFormat("en-US");

const PHASES = {
  waiting: "Waiting to start",
  loading: "Loading pretrained model",
  train: "Extracting training features",
  fit: "Training adapter and classifier",
  test: "Extracting test features",
  evaluate: "Scoring predictions",
  done: "Finished",
};

async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(
      typeof payload.detail === "string"
        ? payload.detail
        : "The request failed.",
    );
  }
  return payload;
}

function duration(seconds) {
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
}

function PanelTitle({ icon: Icon, children }) {
  return (
    <h2>
      <Icon size={19} aria-hidden="true" />
      {children}
    </h2>
  );
}

function ModelField({ side, model, otherModel, options, onChange, disabled }) {
  return (
    <label className="model-field">
      <span className="model-label">
        <span className={`model-key ${side}`} aria-hidden="true">
          {side.toUpperCase()}
        </span>{" "}
        Model {side.toUpperCase()}
      </span>
      <span className="select-wrap">
        <select
          value={model}
          onChange={(event) => onChange(event.target.value)}
          disabled={disabled}
        >
          {options.map(({ id, name }) => (
            <option key={id} value={id} disabled={id === otherModel}>
              {name}
            </option>
          ))}
        </select>
        <ChevronDown size={17} aria-hidden="true" />
      </span>
    </label>
  );
}

function ModelProgress({ step, side, name, status }) {
  const finished = step.phase === "done";
  const stopped = ["failed", "cancelled"].includes(status);
  const percent = finished
    ? 100
    : step.total
      ? (100 * step.done) / step.total
      : 0;
  const count = step.total
    ? `${number.format(step.done)} / ${number.format(step.total)}`
    : "";
  return (
    <li className="progress-row">
      <div className="progress-title">
        <span className={`model-key ${side}`}>{side.toUpperCase()}</span>
        <strong>{name}</strong>
        {finished && (
          <Check size={17} className="done-check" aria-label="Finished" />
        )}
      </div>
      <div className="progress-label">
        <span>{stopped && !finished ? "Stopped" : PHASES[step.phase]}</span>
        <span>{count}</span>
      </div>
      <div
        className="progress-track"
        role="progressbar"
        aria-label={`${name}: ${PHASES[step.phase]}`}
        aria-valuenow={step.total || finished ? Math.round(percent) : undefined}
      >
        <span className={side} style={{ width: `${percent}%` }} />
      </div>
    </li>
  );
}

function RunProgress({ run, selected, names, onCancel, busy }) {
  const options = run?.models || selected;
  const status = run?.status || "ready";
  const preparing =
    status === "running" &&
    Object.values(run.steps).every((step) => step.phase === "waiting");
  const statusText = preparing
    ? "Preparing dataset"
    : {
        ready: "Ready",
        queued: "Queued",
        running: "Running",
        completed: "Complete",
        failed: "Failed",
        cancelling: "Stopping",
        cancelled: "Cancelled",
      }[status];
  return (
    <section
      className="panel progress-panel"
      aria-labelledby="progress-heading"
    >
      <div className="panel-header">
        <div id="progress-heading">
          <PanelTitle icon={Activity}>Run progress</PanelTitle>
        </div>
        <span className={`status ${status}`}>{statusText}</span>
      </div>
      <ul className="progress-list" aria-live="polite">
        {options.map((id, index) => (
          <ModelProgress
            key={id}
            side={SIDES[index]}
            name={names[id]}
            step={run?.steps[id] || { phase: "waiting" }}
            status={status}
          />
        ))}
      </ul>
      {run && ACTIVE.includes(run.status) && (
        <button
          className="cancel-button"
          onClick={onCancel}
          disabled={busy || status === "cancelling"}
        >
          <Square size={13} aria-hidden="true" /> Stop run
        </button>
      )}
      {run?.error && (
        <details className="run-error">
          <summary>View error details</summary>
          <pre>{run.error}</pre>
        </details>
      )}
    </section>
  );
}

const METRICS = [
  [
    "Correct predictions",
    (result) =>
      `${number.format(result.correct)} / ${number.format(result.test_count)}`,
  ],
  ["Macro F1", (result) => result.macro_f1.toFixed(3)],
  [
    "Extract training features",
    (result) => duration(result.train_feature_seconds),
  ],
  [
    "Train adapter & classifier",
    (result) => duration(result.train_head_seconds),
  ],
];

function Results({ report, models, names, saved, running }) {
  const results = models.map((id) =>
    report?.models.find((row) => row.model === names[id]),
  );
  const comparable = results.every(Boolean);
  const gap = comparable
    ? Math.abs(results[0].accuracy - results[1].accuracy) * 100
    : 0;
  const winner =
    comparable && gap > 0
      ? results[Number(results[1].accuracy > results[0].accuracy)].model
      : null;

  return (
    <section
      id="results"
      className="panel results-panel"
      aria-labelledby="results-heading"
    >
      <div className="panel-header results-header">
        <div>
          <div id="results-heading">
            <PanelTitle icon={BarChart3}>Results comparison</PanelTitle>
          </div>
          <p>
            {comparable
              ? `Both models evaluated on the same ${number.format(report.split.test_count)} test images.`
              : "Results appear here when both models finish."}
          </p>
        </div>
        {comparable && (
          <span className="source-pill">
            {saved ? "Saved benchmark" : "Latest run"}{" "}
            <span>· {report.device.toUpperCase()}</span>
          </span>
        )}
      </div>
      {comparable ? (
        <>
          <div className="score-grid">
            {results.map((result, index) => (
              <div className={`score-card ${SIDES[index]}`} key={result.model}>
                <div className="score-name">
                  <span className={`model-key ${SIDES[index]}`}>
                    {SIDES[index].toUpperCase()}
                  </span>
                  {result.model}
                </div>
                <div className="score-value">
                  {(result.accuracy * 100).toFixed(1)}
                  <span>%</span>
                </div>
                <div className="score-label">Test accuracy</div>
                <div className="accuracy-track" aria-hidden="true">
                  <span style={{ width: `${result.accuracy * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
          <table className="metrics">
            <thead>
              <tr>
                <th scope="col">Metric</th>
                {results.map((result, index) => (
                  <th scope="col" key={result.model}>
                    <span className="sr-only">
                      Model {SIDES[index].toUpperCase()}{" "}
                    </span>
                    {result.model}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {METRICS.map(([label, format]) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  {results.map((result) => (
                    <td key={result.model}>{format(result)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="results-note">
            {winner ? (
              <>
                <strong>{winner}</strong> scored {gap.toFixed(1)} percentage
                points higher on this split.
              </>
            ) : (
              "Both models scored the same accuracy on this split."
            )}
          </div>
        </>
      ) : (
        <div className="empty-results">
          <BarChart3 size={27} aria-hidden="true" />
          <p>
            {running
              ? "Experiment in progress"
              : "Run an experiment to compare this pair"}
          </p>
        </div>
      )}
    </section>
  );
}

function App() {
  const [config, setConfig] = useState(null);
  const [selected, setSelected] = useState(DEFAULT_MODELS);
  const [run, setRun] = useState(null);
  const [busy, setBusy] = useState(false);
  const [requestError, setRequestError] = useState("");
  const [pollError, setPollError] = useState("");
  const running = !!run && ACTIVE.includes(run.status);
  const showingRun =
    !!run && run.models.every((id, index) => id === selected[index]);

  useEffect(() => {
    api("/api/config")
      .then((data) => {
        setConfig(data);
        if (data.run) {
          setRun(data.run);
          setSelected(data.run.models);
        }
      })
      .catch((error) => setRequestError(error.message));
  }, []);

  const runId = run?.id;
  useEffect(() => {
    if (!runId || !running) return;
    let active = true;
    let timeout;
    async function poll() {
      try {
        const latest = await api(`/api/runs/${runId}`);
        if (!active) return;
        setRun(latest);
        setPollError("");
        if (!ACTIVE.includes(latest.status)) return;
      } catch {
        if (!active) return;
        setPollError("Progress connection interrupted. Reconnecting…");
      }
      timeout = setTimeout(poll, 1500);
    }
    timeout = setTimeout(poll, 500);
    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, [runId, running]);

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setRequestError("");
    try {
      setRun(
        await api("/api/runs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ models: selected }),
        }),
      );
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    setBusy(true);
    setRequestError("");
    try {
      const latest = await api(`/api/runs/${runId}/cancel`, { method: "POST" });
      setRun((current) => (ACTIVE.includes(current.status) ? latest : current));
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setBusy(false);
    }
  }

  const names = Object.fromEntries(
    (config?.models || []).map(({ id, name }) => [id, name]),
  );
  const liveReport = showingRun ? run.report : null;
  const report = liveReport || (!running ? config?.baseline : null);

  return (
    <>
      <aside className="sidebar">
        <a className="brand" href="#experiment">
          <span className="brand-icon">
            <Layers3 size={21} aria-hidden="true" />
          </span>
          DeepRig
        </a>
        <nav aria-label="Workspace">
          <a className="nav-link current" href="#experiment">
            <FlaskConical size={18} aria-hidden="true" /> Experiment Lab
          </a>
          <a className="nav-link" href="#results">
            <BarChart3 size={18} aria-hidden="true" /> Results
          </a>
        </nav>
      </aside>
      <main id="experiment">
        <header className="page-header">
          <div>
            <h1>Experiment Lab</h1>
            <p>
              Run two image models on the same split and compare their
              performance.
            </p>
          </div>
          <span className="dataset-pill">
            <Database size={16} aria-hidden="true" /> CIFAR-10
          </span>
        </header>
        {(requestError || pollError) && (
          <p role="alert" className="notice">
            <TriangleAlert size={18} /> {requestError || pollError}
          </p>
        )}
        {config ? (
          <>
            <div className="top-grid">
              <section className="panel setup-panel">
                <div className="panel-header">
                  <PanelTitle icon={FlaskConical}>Experiment setup</PanelTitle>
                </div>
                <form onSubmit={submit}>
                  <div className="model-grid">
                    {selected.map((id, index) => (
                      <ModelField
                        key={SIDES[index]}
                        side={SIDES[index]}
                        model={id}
                        otherModel={selected[1 - index]}
                        options={config.models}
                        disabled={running || busy}
                        onChange={(value) =>
                          setSelected((previous) =>
                            previous.map((item, i) =>
                              i === index ? value : item,
                            ),
                          )
                        }
                      />
                    ))}
                  </div>
                  <div className="split-summary">
                    <div className="split-item">
                      <span>Training images</span>
                      <strong>{number.format(config.split.train_count)}</strong>
                    </div>
                    <div className="split-item">
                      <span>Test images</span>
                      <strong>{number.format(config.split.test_count)}</strong>
                    </div>
                    <div className="split-item">
                      <span>Epochs</span>
                      <strong>{config.epochs}</strong>
                    </div>
                    <div className="split-item">
                      <span>Split seed</span>
                      <strong>{config.split.seed}</strong>
                    </div>
                  </div>
                  <div className="setup-footer">
                    <button
                      className="run-button"
                      disabled={running || busy}
                      type="submit"
                    >
                      <Play size={16} fill="currentColor" aria-hidden="true" />{" "}
                      {running ? "Experiment running" : "Run experiment"}
                    </button>
                    <span className="time-note">
                      <Timer size={15} aria-hidden="true" /> Runtime varies by
                      model
                    </span>
                  </div>
                </form>
              </section>
              <RunProgress
                run={showingRun ? run : null}
                selected={selected}
                names={names}
                onCancel={cancel}
                busy={busy}
              />
            </div>
            <Results
              report={report}
              models={selected}
              names={names}
              saved={!liveReport}
              running={running}
            />
          </>
        ) : (
          !requestError && (
            <p role="status" className="loading">
              Loading experiment settings…
            </p>
          )
        )}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<App />);
