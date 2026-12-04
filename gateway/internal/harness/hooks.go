package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// ToolCall represents a single model-invoked tool call before and during execution.
type ToolCall struct {
	ID             string
	Name           string
	Args           json.RawMessage
	ArgumentsError string
}

// PreToolDecision is the structured outcome of PreToolUse.
type PreToolDecision struct {
	UpdatedArgs   json.RawMessage
	Blocked       bool
	ErrorCode     string
	ErrorCategory ErrorCategory
	Reason        string
}

// PostToolOutcome is the structured outcome of PostToolUse / PostToolUseFailure.
type PostToolOutcome struct {
	ModelResult json.RawMessage
	IsError     bool
	Evidence    *EvidenceRecord
}

// SessionCarrier exposes the domain-agnostic state a LifecyclePlugin can inspect and update.
type SessionCarrier interface {
	SessionID() string
	CurrentUserPrompt() string
	CurrentRunSeq() int
	CurrentTurn() int
	EvidenceLedger() *ExecutionEvidenceLedger
	GetDomainState(key string, dst any) bool
	SetDomainState(key string, val any)
}

// LifecyclePlugin defines the clean extension contract for domain plugins.
type LifecyclePlugin interface {
	PrepareRequest(ctx context.Context, s SessionCarrier, system *string) error
	PreToolUse(ctx context.Context, s SessionCarrier, call ToolCall) PreToolDecision
	PostToolUse(ctx context.Context, s SessionCarrier, call ToolCall, rawResult json.RawMessage) PostToolOutcome
	PostToolUseFailure(ctx context.Context, s SessionCarrier, call ToolCall, errResult json.RawMessage) PostToolOutcome
	BeforeStop(ctx context.Context, s SessionCarrier, state StopHookState, answer string) StopDecision
	PreCompact(ctx context.Context, s SessionCarrier) string
}

// ShouldSkipLLMCompaction implements the microcompact-first policy: when zero-token truncation of
// early oversized tool outputs brings the context below 85% of maxTokens, skip the LLM summary call.
func ShouldSkipLLMCompaction(compactedCount, postMicroTokens, maxTokens int) bool {
	if compactedCount <= 0 || maxTokens <= 0 {
		return false
	}
	return postMicroTokens < (maxTokens*85)/100
}

// MicrocompactContent truncates a single oversized tool payload in-place while preserving valid UTF-8.
func MicrocompactContent(content string, maxChars int) (string, bool) {
	if maxChars <= 0 {
		maxChars = 2000
	}
	if len(content) <= maxChars {
		return content, false
	}
	omitted := len(content) - maxChars
	clipped := strings.ToValidUTF8(content[:maxChars], "") +
		fmt.Sprintf(" ...[microcompacted %d chars; artifacts retained in runtime_context]", omitted)
	return clipped, true
}
