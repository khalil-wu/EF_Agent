// Package eeg implements the EEG scientific domain plugin on top of internal/harness:
// split-authority preprocessing contracts, physical preflight gates, provenance-DAG stale
// invalidation, and deterministic artifact/ledger verification.
package eeg

import (
	"encoding/json"
	"strings"

	"eegagent/gateway/internal/contracts"
)

const DomainStateKeyPreprocess = "eeg.preprocess"

// Options configures orthogonal ablation switches for controlled scientific experiments.
type Options struct {
	DisableRequires          bool // no_requires
	DisablePreflightContract bool // no_preflight_contract (w/o C1)
	DisableEvidenceLedger    bool // no_evidence_ledger    (w/o C2)
	DisableDAGInvalidation   bool // no_dag_invalidation   (w/o C3)
	DisableCompletionCheck   bool // no_completion_check   (w/o C4)
}

// PreprocessRequirements captures the immutable user-specified constraints for one signal source.
type PreprocessRequirements struct {
	Quote      string           `json:"quote"`
	Steps      []map[string]any `json:"steps"`
	ExactSteps bool             `json:"exact_steps"`
	FullRecord bool             `json:"full_record,omitempty"`
	Channels   []string         `json:"channels,omitempty"`
}

// PreprocessGoal tracks lineage progress and disk verification for one established signal source.
type PreprocessGoal struct {
	SourceID         string                 `json:"source_id"`
	Requirements     PreprocessRequirements `json:"requirements"`
	Lineage          map[string]int         `json:"lineage"`
	VerifiedArtifact string                 `json:"verified_artifact,omitempty"`
	Issues           []string               `json:"issues,omitempty"`
}

// PreprocessDomainState is persisted in Session.DomainState["eeg.preprocess"].
// UnresolvedError tracks malformed/incomplete preprocess attempts before a valid Quote is established,
// preventing phantom empty goals while ensuring unrecovered broken calls cannot pass as completed.
type PreprocessDomainState struct {
	Goals           []*PreprocessGoal `json:"goals,omitempty"`
	UnresolvedError string            `json:"unresolved_error,omitempty"`
}

// FormatProblems renders unverified preprocessing goals and unresolved attempts for BeforeStop.
func (st *PreprocessDomainState) FormatProblems() []string {
	if st == nil {
		return nil
	}
	var problems []string
	for _, goal := range st.Goals {
		if goal == nil || goal.VerifiedArtifact != "" {
			continue
		}
		issues := strings.Join(goal.Issues, "；")
		if issues == "" {
			issues = "尚无满足本次预处理约束的真实信号产物"
		}
		if goal.SourceID != "" {
			problems = append(problems, goal.SourceID+"："+issues)
		} else {
			problems = append(problems, issues)
		}
	}
	if len(problems) == 0 && st.UnresolvedError != "" {
		problems = append(problems, st.UnresolvedError)
	}
	if len(problems) == 0 {
		return nil
	}
	return []string{"预处理尚未通过验收：" + strings.Join(problems, "；") +
		"。保持原要求修复并核对实际产物；不能只在回答中声称完成。无法满足时明确报告未完成。"}
}

// RenderContractContext formats established preprocessing contracts for <latest_context>.
func RenderContractContext(goals []*PreprocessGoal) string {
	if len(goals) == 0 {
		return ""
	}
	body, _ := json.Marshal(goals)
	return "\n<preprocessing_contract>\n本次用户约束与机器核验状态；不能因参数报错修改要求。verified_artifact 仅表示约束和保存状态通过，不是独立数值金标准评分。\n" +
		string(body) + "\n</preprocessing_contract>"
}

var (
	defaultReadonlyParallel = map[string]bool{
		"search_knowledge": true,
		"knowledge_graph":  true,
		"read_document":    true,
		"read_file":        true,
		"read_artifact":    true,
		"list_files":       true,
		"list_models":      true,
		"device_lookup":    true,
	}
	defaultStreamsProgress = map[string]bool{
		"run_model":         true,
		"recognize_emotion": true,
		"workspace_quality": true,
		"analyze_signal":    true,
		"run_python":        true,
		"clean_artifacts":   true,
	}
	defaultPartialOnError = map[string]bool{
		"run_python": true,
	}
	defaultProgressReportTools = map[string]bool{
		"inspect_record":    true,
		"preprocess":        true,
		"clean_artifacts":   true,
		"segment_signal":    true,
		"extract_features":  true,
		"analyze_signal":    true,
		"workspace_quality": true,
		"run_python":        true,
		"recognize_emotion": true,
		"run_model":         true,
		"plot":              true,
		"read_artifact":     true,
		"export":            true,
	}
	workspaceScopedTools = map[string]bool{
		"workspace_files":   true,
		"workspace_quality": true,
		"write_file":        true,
		"edit_file":         true,
		"save_to_workspace": true,
	}
)

// EnrichToolDefinition fills declarative execution traits when a tool definition omits them
// (e.g. in unit tests or older worker schemas), keeping the core loop free of hardcoded tool names.
func EnrichToolDefinition(def contracts.ToolDefinition) contracts.ToolDefinition {
	if def.ExecutionMode == "" && defaultReadonlyParallel[def.Name] {
		def.ExecutionMode = "readonly_parallel"
	}
	if !def.StreamsProgress && defaultStreamsProgress[def.Name] {
		def.StreamsProgress = true
	}
	if !def.PartialResultOnError && defaultPartialOnError[def.Name] {
		def.PartialResultOnError = true
	}
	return def
}

// IsSubstantiveAnalysisTool reports whether a completed tool call warrants an observed-progress update.
func IsSubstantiveAnalysisTool(name string) bool {
	return defaultProgressReportTools[name]
}

// RequiresAttachedWorkspace reports whether a tool requires an active mounted workspace.
func RequiresAttachedWorkspace(name string) bool {
	return workspaceScopedTools[name]
}
