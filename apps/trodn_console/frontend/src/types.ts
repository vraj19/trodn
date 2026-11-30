export type ProcedureStatus =
  | "draft"
  | "under_validation"
  | "validated"
  | "deprecated";

export type ProcedureOrigin = "authored" | "learned";

export interface ProcedureStep {
  id: string;
  instruction: string;
  condition?: string | null;
  expected_result?: string | null;
  metadata?: Record<string, unknown>;
}

export interface SourceFinding {
  id: string;
  finding_type: "success" | "failure" | "inefficiency" | "risk";
  code: string;
  description: string;
  source: "observed" | "inferred";
  confidence: number;
  evidence_event_ids: string[];
  diagnosis_id: string;
  diagnosis_summary: string;
  experience_id: string;
  source_task: string | null;
}

export interface ProcedureApplication {
  experience_id: string;
  task: string | null;
  agent_id: string | null;
  applied_at: string;
  procedure_followed: boolean;
  outcome_status: string | null;
  outcome_summary: string | null;
  reliability_eligible: boolean;
  exclusion_reason: string | null;
}

export interface ReliabilityStats {
  successes: number;
  failures: number;
  partial: number;
  runs: number;
  excluded: number;
  success_rate: number;
}

export interface ProcedureVersion {
  id: string;
  procedure_id: string;
  version: number;
  status: ProcedureStatus;
  applicability: string[];
  preconditions: string[];
  expected_outcomes: string[];
  constraints: string[];
  warnings: string[];
  source_finding_ids: string[];
  source_experience_id?: string | null;
  steps: ProcedureStep[];
  source_findings: SourceFinding[];
  applications: ProcedureApplication[];
  reliability: ReliabilityStats;
  created_at: string;
  metadata?: Record<string, unknown>;
}

export interface Procedure {
  id: string;
  name: string;
  description: string;
  origin: ProcedureOrigin;
  current_version: number;
  created_at: string;
  latest_status?: ProcedureStatus;
  latest_version?: number;
}

export interface ProcedureDetail extends Procedure {
  versions: ProcedureVersion[];
}