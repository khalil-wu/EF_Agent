package agent

import (
	"encoding/json"
	"strings"

	"eegagent/gateway/internal/contracts"
)

// PreprocessRequirements records the model's extraction, not evaluator ground truth.
// Quote is checked against the actual user request; extraction fidelity still needs auditing.
type PreprocessRequirements struct {
	Quote      string           `json:"quote"`
	Steps      []map[string]any `json:"steps"`
	ExactSteps bool             `json:"exact_steps"`
	FullRecord bool             `json:"full_record,omitempty"`
	Channels   []string         `json:"channels,omitempty"`
}

// PreprocessState survives compaction and interrupted-run resume. A new user request resets it.
type PreprocessState struct {
	SourceID         string                 `json:"source_id"`
	Requirements     PreprocessRequirements `json:"requirements"`
	Lineage          map[string]int         `json:"lineage"`
	VerifiedArtifact string                 `json:"verified_artifact,omitempty"`
	Issues           []string               `json:"issues,omitempty"`
}

func (s *Session) beginPreprocessRequest(text string) {
	s.PreprocessRequest = text
	s.Preprocessing = nil
	s.CompletionFailure = ""
}

func preprocessingContext(s *Session) string {
	if len(s.Preprocessing) == 0 {
		return ""
	}
	body, _ := json.Marshal(s.Preprocessing)
	return "\n<preprocessing_contract>\n本次用户约束与机器核验状态；不能因参数报错修改要求。verified_artifact 仅表示约束和保存状态通过，不是独立数值金标准评分。\n" +
		string(body) + "\n</preprocessing_contract>"
}

// The extra field belongs to the harness. The scientific worker API is unchanged.
func preprocessingSchema(raw json.RawMessage) json.RawMessage {
	return json.RawMessage(contracts.PreprocessPlanSchema)
}

func (s *Session) preprocessingProblems() []string {
	var problems []string
	for _, goal := range s.Preprocessing {
		if goal.VerifiedArtifact != "" {
			continue
		}
		issues := strings.Join(goal.Issues, "；")
		if issues == "" {
			issues = "尚无满足本次预处理约束的真实信号产物"
		}
		problems = append(problems, goal.SourceID+"："+issues)
	}
	if len(problems) == 0 {
		return nil
	}
	return []string{"预处理尚未通过验收：" + strings.Join(problems, "；") +
		"。保持原要求修复并核对实际产物；不能只在回答中声称完成。无法满足时明确报告未完成。"}
}
