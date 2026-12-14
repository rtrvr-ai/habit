"""Habit by Retriever AI: Train AI agents on production traces."""

from .audit import (
    CorpusAuditSummary,
    EpisodeAuditResult,
    audit_corpus,
    audit_episode,
    detect_eval_awareness_or_grader_probe,
    is_infra_invalid_event,
    write_html_report,
)
from .compiler import (
    Sim2RealDriftDetector,
    Sim2RealDriftReport,
    compile_episode_to_twin,
    load_twin,
    load_twin_sealed,
    mine_cross_trace_invariants,
    save_twin,
    save_twin_sealed,
)
from .harbor import export_twin_to_harbor, verify_harbor_export
from .ingest import episode_to_atif, iter_traces, load_traces, parse_atif_record
from .ir import ArtifactBlob, EpisodeIR, EventRecord, ForkHandle, HumanRescueDelta, StateSnapshot
from .proxy import HabitModelGatewayProxy
from .router import InlineProductionTripwire, NonExchangeableACIRouter
from .scrub import ConstraintPreservingScrubber, verify_zero_pii_leak
from .sdk import TraceRecorder, trace_agent
from .security import (
    CryptoAgileAttestation,
    HashChainedAuditLogger,
    SecurityViolationError,
    resolve_confined_path,
    sanitize_untrusted_tool_text,
    sign_cnsa2_attestation,
    verify_cnsa2_attestation,
)
from .spectrum import (
    ForbiddenContradiction,
    RubricCriterion,
    SpectrumCheckOutcome,
    SpectrumCheckSpec,
    SpectrumEvaluationReport,
    auto_select_verifier_segment,
    evaluate_safe_predicate,
    evaluate_single_spectrum_check,
    evaluate_verifier_spectrum,
    get_registered_verifiers,
    register_verifier,
)
from .squeeze import (
    LearnabilityCalibrationReport,
    TwinCalibrationItem,
    calibrate_twin_learnability,
    export_squeeze_bundle,
    find_causal_pivot_cadd,
    run_four_rung_squeeze,
)
from .store import TraceSQLiteStore
from .trl_env import HabitTRLEnv, evaluate_trl_env, fork_trl_env, score_trl_env, trl_reward_func
from .twin import (
    AgentTwinHandle,
    ForkableTwinEnv,
    PublicTwinTask,
    SealedVerifierVault,
    TwinAction,
    TwinSpec,
)
from .verifier import certify_verifier_ipt, verify_sealed_episode, verify_twin_episode

__version__ = "0.2.0"

__all__ = [
    "AgentTwinHandle",
    "ArtifactBlob",
    "ConstraintPreservingScrubber",
    "CorpusAuditSummary",
    "CryptoAgileAttestation",
    "EpisodeAuditResult",
    "EpisodeIR",
    "EventRecord",
    "ForbiddenContradiction",
    "ForkHandle",
    "ForkableTwinEnv",
    "HabitModelGatewayProxy",
    "HabitTRLEnv",
    "HashChainedAuditLogger",
    "HumanRescueDelta",
    "InlineProductionTripwire",
    "LearnabilityCalibrationReport",
    "NonExchangeableACIRouter",
    "PublicTwinTask",
    "RubricCriterion",
    "SealedVerifierVault",
    "SecurityViolationError",
    "Sim2RealDriftDetector",
    "Sim2RealDriftReport",
    "SpectrumCheckOutcome",
    "SpectrumCheckSpec",
    "SpectrumEvaluationReport",
    "StateSnapshot",
    "TraceRecorder",
    "TraceSQLiteStore",
    "TwinAction",
    "TwinCalibrationItem",
    "TwinSpec",
    "audit_corpus",
    "audit_episode",
    "auto_select_verifier_segment",
    "calibrate_twin_learnability",
    "certify_verifier_ipt",
    "compile_episode_to_twin",
    "detect_eval_awareness_or_grader_probe",
    "episode_to_atif",
    "evaluate_safe_predicate",
    "evaluate_single_spectrum_check",
    "evaluate_trl_env",
    "evaluate_verifier_spectrum",
    "export_squeeze_bundle",
    "export_twin_to_harbor",
    "find_causal_pivot_cadd",
    "fork_trl_env",
    "get_registered_verifiers",
    "is_infra_invalid_event",
    "iter_traces",
    "load_traces",
    "load_twin",
    "load_twin_sealed",
    "mine_cross_trace_invariants",
    "parse_atif_record",
    "register_verifier",
    "resolve_confined_path",
    "run_four_rung_squeeze",
    "sanitize_untrusted_tool_text",
    "save_twin",
    "save_twin_sealed",
    "score_trl_env",
    "sign_cnsa2_attestation",
    "trace_agent",
    "trl_reward_func",
    "verify_cnsa2_attestation",
    "verify_harbor_export",
    "verify_sealed_episode",
    "verify_twin_episode",
    "verify_zero_pii_leak",
    "write_html_report",
]
