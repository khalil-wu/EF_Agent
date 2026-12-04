package hooks

import (
	"context"
	"encoding/json"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/domain/eeg"
)

type preprocessCall = eeg.PreprocessCompiledCall

func checkPreprocessSource(storage string, s *agent.Session, call agent.ToolCall) string {
	st := s.LoadPreprocessDomainState()
	reason := eeg.CheckPreprocessSource(storage, s.Manifests, s.CurrentUserPrompt(), st, call.Args)
	s.SavePreprocessDomainState(st)
	return reason
}

func beforePreprocess(s *agent.Session, call agent.ToolCall) (bool, string) {
	st := s.LoadPreprocessDomainState()
	blocked, reason := eeg.BeforePreprocess(s.CurrentUserPrompt(), st, call.Args)
	s.SavePreprocessDomainState(st)
	return blocked, reason
}

func afterPreprocess(storage string, s *agent.Session, call agent.ToolCall, result json.RawMessage, failed bool) (json.RawMessage, bool) {
	if call.Name != "preprocess" {
		return result, failed
	}
	st := s.LoadPreprocessDomainState()
	out, isErr := eeg.AfterPreprocess(storage, s.Manifests, st, call.Args, result, failed)
	s.SavePreprocessDomainState(st)
	return out, isErr
}

// PreprocessingCompletionCheck runs disk re-verification and stratified StopGuardFSM checks with default EEG options.
func PreprocessingCompletionCheck(storage string, rounds int) func(context.Context, *agent.Session, string) (bool, string) {
	return PreprocessingCompletionCheckWithOptions(storage, rounds, eeg.Options{})
}

// PreprocessingCompletionCheckWithOptions runs disk re-verification and stratified StopGuardFSM checks under explicit ablation options.
func PreprocessingCompletionCheckWithOptions(storage string, rounds int, opts eeg.Options) func(context.Context, *agent.Session, string) (bool, string) {
	return agent.CompletionCheckWithOptions(storage, rounds, opts)
}
