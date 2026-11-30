import { useEffect, useState } from "react";
import type { ReactNode } from "react";

import { getProcedure, getProcedures } from "./api";
import type {
  Procedure,
  ProcedureApplication,
  ProcedureDetail,
  ProcedureVersion,
  ReliabilityStats,
  SourceFinding,
} from "./types";

const STATUSES = [
  "all",
  "draft",
  "under_validation",
  "validated",
  "deprecated",
] as const;

const ORIGINS = ["all", "learned", "authored"] as const;

function formatLabel(value?: string | null): string {
  if (!value) return "Unknown";

  return value
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function formatDate(value?: string | null): string {
  if (!value) return "Unknown";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "Unknown";

  return date.toLocaleDateString();
}

function formatPercentage(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function StatusBadge({ status }: { status?: string }) {
  return (
    <span className={`status status-${status ?? "unknown"}`}>
      {formatLabel(status)}
    </span>
  );
}

function OriginBadge({ origin }: { origin: string }) {
  return (
    <span className={`origin origin-${origin}`}>
      {origin}
    </span>
  );
}

function App() {
  const [procedures, setProcedures] = useState<Procedure[]>([]);
  const [selected, setSelected] = useState<ProcedureDetail | null>(null);

  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const [origin, setOrigin] = useState("all");

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();

    async function loadProcedures() {
      setLoading(true);
      setError("");

      try {
        const result = await getProcedures(
          search,
          status === "all" ? "" : status,
          controller.signal,
          origin === "all" ? "" : origin,
        );

        setProcedures(result);
      } catch (err) {
        if (err instanceof Error && err.name === "AbortError") {
          return;
        }

        setError(
          "Unable to load procedures. Check that the backend is running.",
        );
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    const timeout = window.setTimeout(loadProcedures, 250);

    return () => {
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [search, status, origin]);

  async function openProcedure(procedure: Procedure) {
    setDetailLoading(true);
    setError("");

    try {
      const detail = await getProcedure(procedure.id);
      setSelected(detail);
    } catch {
      setError("Unable to load procedure details.");
    } finally {
      setDetailLoading(false);
    }
  }

  function backToLibrary() {
    setSelected(null);
    setError("");
  }

  const learnedCount = procedures.filter(
    (procedure) => procedure.origin === "learned",
  ).length;

  const authoredCount = procedures.filter(
    (procedure) => procedure.origin === "authored",
  ).length;

  const validatedCount = procedures.filter(
    (procedure) => procedure.latest_status === "validated",
  ).length;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">t</div>
          <div className="brand-copy">
            <span>trodn</span>
          </div>
          <p className="brand-tagline">Your agent runs tasks. Trodn learns.</p>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <button
          className={`nav-item ${!selected ? "active" : ""}`}
          onClick={backToLibrary}
        >
          <span className="nav-icon">◫</span>
          Procedure Library
        </button>

        <div className="sidebar-footer">
          <span className="connection-dot" />
          Local instance
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Trodn</span>
            <span className="breadcrumb-separator">/</span>
            <span>
              {selected ? selected.name : "Procedure Library"}
            </span>
          </div>

          <div className="local-label">LOCAL ENVIRONMENT</div>
        </header>

        <div className="content">
          {selected ? (
            <ProcedureView
              key={selected.id}
              procedure={selected}
              onBack={backToLibrary}
            />
          ) : (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">KNOWLEDGE BASE</div>
                  <h1>Procedure Library</h1>
                  <p>
                    Reusable procedures discovered and refined through
                    agent experience.
                  </p>
                </div>

                <div className="library-count">
                  <strong>{procedures.length}</strong>
                  <span>matching procedures</span>
                </div>
              </section>

              <section className="stats-grid">
                <StatCard
                  label="Matching procedures"
                  value={procedures.length}
                />
                <StatCard
                  label="Learned"
                  value={learnedCount}
                />
                <StatCard
                  label="Authored"
                  value={authoredCount}
                />
                <StatCard
                  label="Validated"
                  value={validatedCount}
                />
              </section>

              <section className="library-section">
                <div className="library-toolbar">
                  <div className="search-box">
                    <span>⌕</span>
                    <input
                      aria-label="Search procedures"
                      placeholder="Search procedures..."
                      value={search}
                      onChange={(event) =>
                        setSearch(event.target.value)
                      }
                    />
                  </div>

                  <select
                    aria-label="Filter by status"
                    value={status}
                    onChange={(event) =>
                      setStatus(event.target.value)
                    }
                  >
                    {STATUSES.map((item) => (
                      <option key={item} value={item}>
                        {item === "all"
                          ? "All statuses"
                          : formatLabel(item)}
                      </option>
                    ))}
                  </select>

                  <select
                    aria-label="Filter by origin"
                    value={origin}
                    onChange={(event) =>
                      setOrigin(event.target.value)
                    }
                  >
                    {ORIGINS.map((item) => (
                      <option key={item} value={item}>
                        {item === "all"
                          ? "All origins"
                          : formatLabel(item)}
                      </option>
                    ))}
                  </select>
                </div>

                {error && (
                  <div className="error-message" role="alert">
                    {error}
                  </div>
                )}

                {loading ? (
                  <div className="empty-state" role="status">
                    Loading procedures...
                  </div>
                ) : procedures.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-icon">◇</div>
                    <h3>No procedures found</h3>
                    <p>
                      Procedures will appear here as agents learn
                      and validate reusable ways of working.
                    </p>
                  </div>
                ) : (
                  <div className="procedure-list">
                    {procedures.map((procedure) => (
                      <button
                        className="procedure-card"
                        key={procedure.id}
                        onClick={() => openProcedure(procedure)}
                      >
                        <div className="procedure-card-main">
                          <div className="procedure-card-title">
                            <h3>{procedure.name}</h3>
                            <OriginBadge origin={procedure.origin} />
                          </div>

                          <p>
                            {procedure.description ||
                              "No description provided."}
                          </p>

                          <div className="procedure-meta">
                            <span>
                              Version{" "}
                              {procedure.latest_version ??
                                procedure.current_version}
                            </span>

                            <span className="meta-dot">·</span>

                            <span>
                              {formatDate(procedure.created_at)}
                            </span>
                          </div>
                        </div>

                        <div className="procedure-card-right">
                          <StatusBadge
                            status={procedure.latest_status}
                          />
                          <span className="card-arrow">↗</span>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </>
          )}

          {detailLoading && (
            <div className="loading-overlay" role="status">
              Loading procedure...
            </div>
          )}

          {selected && error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function StatCard({
  label,
  value,
}: {
  label: string;
  value: number;
}) {
  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ProcedureView({
  procedure,
  onBack,
}: {
  procedure: ProcedureDetail;
  onBack: () => void;
}) {
  const [activeVersionId, setActiveVersionId] = useState(
    procedure.versions[0]?.id ?? "",
  );

  const activeVersion = procedure.versions.find(
    (version) => version.id === activeVersionId,
  );

  return (
    <section className="detail-view">
      <button className="back-button" onClick={onBack}>
        ← Back to library
      </button>

      <div className="eyebrow">PROCEDURE DETAIL</div>

      <div className="detail-heading">
        <div>
          <h1>{procedure.name}</h1>
          <p>{procedure.description}</p>
        </div>

        <OriginBadge origin={procedure.origin} />
      </div>

      {activeVersion ? (
        <>
          <div className="detail-summary">
            <div>
              <span className="detail-label">Selected version</span>
              <strong>v{activeVersion.version}</strong>
            </div>

            <div>
              <span className="detail-label">Lifecycle status</span>
              <StatusBadge status={activeVersion.status} />
            </div>

            <div>
              <span className="detail-label">Created</span>
              <strong>{formatDate(activeVersion.created_at)}</strong>
            </div>
          </div>

          <DetailSection title="Instructions">
            {activeVersion.steps?.length ? (
              <ol className="steps-list">
                {activeVersion.steps.map((step, index) => (
                  <li key={step.id || index}>
                    <strong>{step.instruction}</strong>

                    {step.condition && (
                      <p>Condition: {step.condition}</p>
                    )}

                    {step.expected_result && (
                      <p>
                        Expected result: {step.expected_result}
                      </p>
                    )}
                  </li>
                ))}
              </ol>
            ) : (
              <p className="muted">No instructions recorded.</p>
            )}
          </DetailSection>

          <DetailSection title="Applicability">
            <TagList items={activeVersion.applicability} />
          </DetailSection>

          <DetailSection title="Preconditions">
            <TagList items={activeVersion.preconditions} />
          </DetailSection>

          <DetailSection title="Expected outcomes">
            <TagList items={activeVersion.expected_outcomes} />
          </DetailSection>

          <DetailSection title="Constraints">
            <TagList items={activeVersion.constraints} />
          </DetailSection>

          <DetailSection title="Warnings">
            <TagList items={activeVersion.warnings} />
          </DetailSection>

          <VersionHistory
            versions={procedure.versions}
            activeVersionId={activeVersionId}
            onSelect={setActiveVersionId}
          />

          <ProvenanceSection
            findings={activeVersion.source_findings}
            sourceExperienceId={activeVersion.source_experience_id}
          />

          <ReliabilitySection
            reliability={activeVersion.reliability}
            applications={activeVersion.applications}
          />
        </>
      ) : (
        <div className="empty-state">
          No versions recorded for this procedure.
        </div>
      )}
    </section>
  );
}

function DetailSection({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <section className="detail-section">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function TagList({ items }: { items?: string[] }) {
  if (!items?.length) {
    return <p className="muted">None recorded.</p>;
  }

  return (
    <div className="tag-list">
      {items.map((item, index) => (
        <span className="tag" key={`${item}-${index}`}>
          {item}
        </span>
      ))}
    </div>
  );
}

function VersionHistory({
  versions,
  activeVersionId,
  onSelect,
}: {
  versions: ProcedureVersion[];
  activeVersionId: string;
  onSelect: (id: string) => void;
}) {
  return (
    <DetailSection title="Version history">
      <div className="version-list">
        {versions.map((version) => (
          <button
            className={`version-row ${
              activeVersionId === version.id ? "active" : ""
            }`}
            key={version.id}
            onClick={() => onSelect(version.id)}
          >
            <strong>Version {version.version}</strong>
            <StatusBadge status={version.status} />
            <span className="version-date">
              {formatDate(version.created_at)}
            </span>
          </button>
        ))}
      </div>
    </DetailSection>
  );
}

function ProvenanceSection({
  findings,
  sourceExperienceId,
}: {
  findings: SourceFinding[];
  sourceExperienceId?: string | null;
}) {
  return (
    <DetailSection title="Learning provenance">
      <p className="section-description">
        Original findings that contributed to this procedure version.
      </p>

      {!findings?.length && !sourceExperienceId ? (
        <p className="muted">No source findings recorded.</p>
      ) : !findings?.length ? (
        <div className="evidence-list">
          <article className="evidence-card">
            <p>
              Success-based provenance: source experience{" "}
              <code>{sourceExperienceId}</code>
            </p>
          </article>
        </div>
      ) : (
        <div className="evidence-list">
          {findings.map((finding) => (
            <article className="evidence-card" key={finding.id}>
              <div className="evidence-card-heading">
                <div>
                  <strong>{finding.code}</strong>
                  <span className="finding-type">
                    {formatLabel(finding.finding_type)}
                  </span>
                </div>

                <span className="confidence">
                  {(finding.confidence * 100).toFixed(0)}% confidence
                </span>
              </div>

              <p>{finding.description}</p>

              <div className="evidence-meta">
                <span>{formatLabel(finding.source)}</span>
                <span>Diagnosis: {finding.diagnosis_summary}</span>
                <span>
                  Experience: {finding.source_task || finding.experience_id}
                </span>
              </div>

              {finding.evidence_event_ids.length > 0 && (
                <div className="event-reference">
                  Evidence events:{" "}
                  {finding.evidence_event_ids.join(", ")}
                </div>
              )}
            </article>
          ))}
        </div>
      )}
    </DetailSection>
  );
}

function ReliabilitySection({
  reliability,
  applications,
}: {
  reliability: ReliabilityStats;
  applications: ProcedureApplication[];
}) {
  const stats = reliability ?? {
    successes: 0,
    failures: 0,
    partial: 0,
    runs: 0,
    excluded: 0,
    success_rate: 0,
  };

  return (
    <>
      <DetailSection title="Application reliability">
        <p className="section-description">
          Reliability is calculated only from eligible, independently
          observed applications with usable outcomes.
        </p>

        <div className="reliability-grid">
          <ReliabilityCard
            label="Success rate"
            value={formatPercentage(stats.success_rate)}
          />
          <ReliabilityCard
            label="Eligible runs"
            value={stats.runs}
          />
          <ReliabilityCard
            label="Successful"
            value={stats.successes}
          />
          <ReliabilityCard
            label="Failed"
            value={stats.failures}
          />
          <ReliabilityCard
            label="Partial"
            value={stats.partial}
          />
          <ReliabilityCard
            label="Excluded"
            value={stats.excluded}
          />
        </div>
      </DetailSection>

      <DetailSection title="Application evidence">
        <p className="section-description">
          Recorded applications are shown separately from confirmed
          procedure following and reliability-eligible runs.
        </p>

        {!applications?.length ? (
          <p className="muted">No application events recorded.</p>
        ) : (
          <div className="application-list">
            {applications.map((application) => (
              <ApplicationCard
                key={application.experience_id}
                application={application}
              />
            ))}
          </div>
        )}
      </DetailSection>
    </>
  );
}

function ReliabilityCard({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div className="reliability-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ApplicationCard({
  application,
}: {
  application: ProcedureApplication;
}) {
  return (
    <article className="application-card">
      <div className="application-heading">
        <div>
          <strong>
            {application.task || application.experience_id}
          </strong>
          <span className="application-date">
            {formatDate(application.applied_at)}
          </span>
        </div>

        <span
          className={`eligibility ${
            application.reliability_eligible
              ? "eligible"
              : "excluded"
          }`}
        >
          {application.reliability_eligible
            ? "Included in reliability"
            : "Excluded from reliability"}
        </span>
      </div>

      <div className="application-meta">
        <span>
          Agent: {application.agent_id || "Unknown"}
        </span>

        <span>
          Followed: {application.procedure_followed ? "Yes" : "No"}
        </span>

        <span>
          Outcome: {formatLabel(application.outcome_status)}
        </span>
      </div>

      {application.outcome_summary && (
        <p>{application.outcome_summary}</p>
      )}

      {application.exclusion_reason && (
        <p className="exclusion-reason">
          Exclusion reason: {application.exclusion_reason}
        </p>
      )}
    </article>
  );
}

export default App;