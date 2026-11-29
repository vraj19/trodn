import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";

import App from "../../../../apps/trodn_console/frontend/src/App";

import {
  getProcedure,
  getProcedures,
} from "../../../../apps/trodn_console/frontend/src/api";

import type {
  Procedure,
  ProcedureDetail,
} from "../../../../apps/trodn_console/frontend/src/types";

vi.mock(
  "../../../../apps/trodn_console/frontend/src/api",
  () => ({
    getProcedure: vi.fn(),
    getProcedures: vi.fn(),
  }),
);

const procedure: Procedure = {
  id: "procedure-1",
  name: "API recovery",
  description: "Recover from API rate limits.",
  origin: "learned",
  current_version: 1,
  latest_version: 1,
  latest_status: "validated",
  created_at: "2026-11-29T10:00:00+00:00",
};

const detail: ProcedureDetail = {
  ...procedure,
  versions: [
    {
      id: "version-1",
      procedure_id: "procedure-1",
      version: 1,
      status: "validated",
      created_at: "2026-11-29T10:00:00+00:00",
      applicability: ["customer_data_retrieval"],
      preconditions: ["API request returned 429"],
      expected_outcomes: ["Customer profile retrieved"],
      constraints: ["Respect retry constraints"],
      warnings: [],
      source_finding_ids: ["finding-1"],
      steps: [
        {
          id: "step-1",
          instruction: "Inspect the API response",
          expected_result: "Identify rate-limit response",
        },
      ],
      source_findings: [
        {
          id: "finding-1",
          finding_type: "failure",
          code: "API_RATE_LIMIT",
          description: "The API returned a rate-limit response.",
          source: "observed",
          confidence: 0.95,
          evidence_event_ids: ["event-1"],
          diagnosis_id: "diagnosis-1",
          diagnosis_summary: "API rate-limit diagnosis",
          experience_id: "experience-1",
          source_task: "Recover from API rate limits",
        },
      ],
      applications: [
        {
          experience_id: "application-1",
          task: "Recover customer profile",
          agent_id: "agent-1",
          applied_at: "2026-11-29T11:00:00+00:00",
          procedure_followed: true,
          outcome_status: "success",
          outcome_summary: "Customer profile retrieved.",
          reliability_eligible: true,
          exclusion_reason: null,
        },
        {
          experience_id: "application-2",
          task: "Recover another customer profile",
          agent_id: "agent-2",
          applied_at: "2026-11-29T12:00:00+00:00",
          procedure_followed: false,
          outcome_status: "failure",
          outcome_summary: "Recovery did not complete.",
          reliability_eligible: false,
          exclusion_reason: "Procedure not confirmed as followed",
        },
      ],
      reliability: {
        successes: 1,
        failures: 0,
        partial: 0,
        runs: 1,
        excluded: 1,
        success_rate: 1,
      },
    },
  ],
};

describe("Trodn Console", () => {
  beforeEach(() => {
    vi.resetAllMocks();

    vi.mocked(getProcedures).mockResolvedValue([procedure]);
    vi.mocked(getProcedure).mockResolvedValue(detail);
  });

  afterEach(() => {
    cleanup();
  });

  it("renders the Procedure Library", async () => {
    render(<App />);

    expect(
      await screen.findByRole("heading", {
        name: "Procedure Library",
      }),
    ).toBeInTheDocument();

    expect(await screen.findByText("API recovery")).toBeInTheDocument();
    expect(screen.getByText("learned")).toBeInTheDocument();
    expect(
      within(
        screen.getByRole("button", {
          name: /API recovery/,
        }),
      ).getByText("Validated"),
    ).toBeInTheDocument();
  });

  it("loads procedures using search and filters", async () => {
    render(<App />);

    await screen.findByText("API recovery");

    fireEvent.change(
      screen.getByRole("textbox", {
        name: "Search procedures",
      }),
      {
        target: { value: "API" },
      },
    );

    fireEvent.change(
      screen.getByRole("combobox", {
        name: "Filter by status",
      }),
      {
        target: { value: "validated" },
      },
    );

    fireEvent.change(
      screen.getByRole("combobox", {
        name: "Filter by origin",
      }),
      {
        target: { value: "learned" },
      },
    );

    await waitFor(() => {
      expect(getProcedures).toHaveBeenLastCalledWith(
        "API",
        "validated",
        expect.any(AbortSignal),
        "learned",
      );
    });
  });

  it("opens procedure details and displays instructions", async () => {
    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    expect(
      await screen.findByText("PROCEDURE DETAIL"),
    ).toBeInTheDocument();

    expect(
      screen.getByText("Inspect the API response"),
    ).toBeInTheDocument();

    expect(
      screen.getByText(
        /Expected result:\s*Identify rate-limit response/,
      ),
    ).toBeInTheDocument();

    expect(
      screen.getByText("customer_data_retrieval"),
    ).toBeInTheDocument();
  });

  it("displays source finding provenance", async () => {
    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    expect(
      await screen.findByText("API_RATE_LIMIT"),
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Diagnosis: API rate-limit diagnosis/),
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Experience: Recover from API rate limits/),
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Evidence events:\s*event-1/),
    ).toBeInTheDocument();
  });

  it("displays reliability metrics from the backend", async () => {
    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    expect(
      await screen.findByText("Application reliability"),
    ).toBeInTheDocument();

    expect(screen.getByText("100.0%")).toBeInTheDocument();

    const eligibleRuns = screen.getByText("Eligible runs");
    const metricCard = eligibleRuns.parentElement;

    expect(metricCard).not.toBeNull();

    expect(
      within(metricCard!).getByText("1"),
    ).toBeInTheDocument();

    expect(screen.getByText("Excluded")).toBeInTheDocument();
  });

  it("distinguishes recorded applications from reliability-eligible runs", async () => {
    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    expect(
      await screen.findByText("Included in reliability"),
    ).toBeInTheDocument();

    expect(
      screen.getByText("Excluded from reliability"),
    ).toBeInTheDocument();

    expect(
      screen.getByText(
        "Exclusion reason: Procedure not confirmed as followed",
      ),
    ).toBeInTheDocument();

    expect(
      screen.getByText("Followed: No"),
    ).toBeInTheDocument();
  });

  it("allows selecting an older procedure version", async () => {
    const olderVersion = {
      ...detail.versions[0],
      id: "version-0",
      version: 0,
      status: "draft" as const,
      steps: [
        {
          id: "step-old",
          instruction: "Check the API response",
        },
      ],
      source_findings: [],
      applications: [],
      reliability: {
        successes: 0,
        failures: 0,
        partial: 0,
        runs: 0,
        excluded: 0,
        success_rate: 0,
      },
    };

    vi.mocked(getProcedure).mockResolvedValue({
      ...detail,
      versions: [detail.versions[0], olderVersion],
    });

    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    fireEvent.click(
      await screen.findByRole("button", {
        name: /Version 0/,
      }),
    );

    expect(
      screen.getByText("Check the API response"),
    ).toBeInTheDocument();

    expect(
      screen.getByText("No source findings recorded."),
    ).toBeInTheDocument();
  });

  it("returns to the Procedure Library", async () => {
    render(<App />);

    fireEvent.click(
      await screen.findByRole("button", {
        name: /API recovery/,
      }),
    );

    fireEvent.click(
      await screen.findByRole("button", {
        name: /Back to library/,
      }),
    );

    expect(
      await screen.findByRole("heading", {
        name: "Procedure Library",
      }),
    ).toBeInTheDocument();
  });

  it("shows an error when the API cannot load procedures", async () => {
    vi.mocked(getProcedures).mockRejectedValue(
      new Error("Connection refused"),
    );

    render(<App />);

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent("Unable to load procedures.");
  });
});