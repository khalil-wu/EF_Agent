package agent

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"eegagent/gateway/internal/contracts"
)

func TestUnverifiedProcessingCannotBecomeSuccessfulWhenReflectionBudgetEnds(t *testing.T) {
	config := Config{
		LLM:      fakeLLM(t, []string{sse(textChunk("已全部完成。"))}),
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(0)},
	}
	s := &Session{PreprocessRequest: "原始要求", Preprocessing: []*PreprocessState{
		{SourceID: "sig_123456", Issues: []string{"bandpass.method 不匹配"}},
	}}
	_, err := Run(context.Background(), config, s, "", func(Event) {})
	if err == nil || !strings.Contains(err.Error(), "completion_validation_failed") {
		t.Fatalf("unverified output was accepted: %v", err)
	}
	if s.Messages[len(s.Messages)-1].Phase != "interrupted" || len(s.Preprocessing) != 1 {
		t.Fatal("resuming must retain requirements and mark the failed candidate interrupted")
	}
}

func TestNewUserRequestDoesNotReuseOldProcessingAcceptance(t *testing.T) {
	config := Config{
		LLM:      fakeLLM(t, []string{sse(textChunk("这次按新的采样率要求处理。"))}),
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
	}
	s := &Session{PreprocessRequest: "降采样到125 Hz", Preprocessing: []*PreprocessState{
		{SourceID: "sig_123456", VerifiedArtifact: "art_aaaaaa"},
	}}
	_, err := Run(context.Background(), config, s, "改为100 Hz，其余不变", func(Event) {})
	if err != nil || len(s.Preprocessing) != 0 || s.PreprocessRequest != "改为100 Hz，其余不变" {
		t.Fatalf("stale acceptance leaked into a revised request: %+v %v", s.Preprocessing, err)
	}
}

func TestPreprocessingRequirementsAreExposedWithoutChangingWorkerSchema(t *testing.T) {
	raw := `{"type":"object","properties":{"source_id":{"type":"string"},"steps":{"type":"array"}},"required":["source_id","steps"]}`
	config := Config{AllTools: map[string]contracts.ToolDefinition{
		"preprocess": {Name: "preprocess", InputSchema: []byte(raw)},
	}}
	for _, tool := range visibleToolSpecs(config, &Session{}) {
		if tool.Function.Name == "preprocess" {
			if !strings.Contains(string(tool.Function.Parameters), `"operations"`) || !strings.Contains(string(tool.Function.Parameters), `"chosen"`) {
				t.Fatal("native model did not receive the single-plan interface")
			}
			if string(config.AllTools["preprocess"].InputSchema) != raw {
				t.Fatal("shared scientific worker schema was mutated")
			}
			return
		}
	}
	t.Fatal("preprocess missing from native tool interface")
}

func TestPreparationTracksMalformedCallsWithoutHidingProtocolErrors(t *testing.T) {
	s := &Session{}
	cfg := Config{Hooks: Hooks{
		PrepareTool: func(_ context.Context, session *Session, call ToolCall) (ToolCall, error) {
			session.Preprocessing = []*PreprocessState{{Issues: []string{"参数无效，尚未执行"}}}
			return call, fmt.Errorf("compilation failed")
		},
	}}
	result, failed := executeOne(context.Background(), cfg, s,
		ToolCall{Name: "preprocess", Args: []byte(`{"`), ArgumentsError: "invalid JSON"}, func(Event) {})
	if !failed || !strings.Contains(string(result), "bad_args") || !strings.Contains(string(result), "invalid JSON") ||
		len(s.preprocessingProblems()) == 0 {
		t.Fatalf("lost pending work or protocol diagnostics: %s", result)
	}
}
