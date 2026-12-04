// Package harness provides domain-agnostic execution control, structured error
// classification, evidence ledger tracking, and bounded completion verification.
package harness

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// ErrorCategory classifies tool failures into five recovery regimes.
type ErrorCategory string

const (
	ErrCatInvalidArgs      ErrorCategory = "invalid_args"
	ErrCatPrecondition     ErrorCategory = "precondition_failed"
	ErrCatExecutionFailed  ErrorCategory = "execution_failed"
	ErrCatDomainInfeasible ErrorCategory = "domain_infeasible"
	ErrCatTransientInfra   ErrorCategory = "transient_infra"
)

var (
	lineNumRe    = regexp.MustCompile(`(?i)(?:\bline\s+\d+\b|:\d+(?::\d+)?\b)`)
	scriptRunRe  = regexp.MustCompile(`\brun_\d+\.(?:py|out|json|txt)\b`)
	hexAddrRe    = regexp.MustCompile(`\b0x[0-9a-fA-F]{6,}\b`)
	multiSpaceRe = regexp.MustCompile(`\s+`)
)

// RecoverableByRetry reports whether tweaking arguments and retrying the same direction makes sense.
func RecoverableByRetry(cat ErrorCategory) bool {
	return cat != ErrCatDomainInfeasible
}

// ClassifyError infers a structured ErrorCategory from an error code and message when not explicitly tagged.
func ClassifyError(code, msg string) ErrorCategory {
	lowerCode := strings.ToLower(strings.TrimSpace(code))
	lowerMsg := strings.ToLower(msg)
	switch lowerCode {
	case "domain_infeasible", "infeasible", "passband_conflict", "layout_unknown":
		return ErrCatDomainInfeasible
	case "bad_args", "bad_plan", "bad_question", "invalid_argument", "missing_argument", "schema_error", "validation_error":
		return ErrCatInvalidArgs
	case "precondition_failed", "requires_failed", "stale_artifact", "permission_denied", "manual_skill", "unknown_skill", "unknown_tool":
		return ErrCatPrecondition
	case "transient_infra", "timeout", "unreachable":
		return ErrCatTransientInfra
	}
	if strings.Contains(lowerMsg, "不可逆") || strings.Contains(lowerMsg, "前置物理条件冲突") ||
		strings.Contains(lowerMsg, "阻带") || strings.Contains(lowerMsg, "通道拓扑未知") {
		return ErrCatDomainInfeasible
	}
	if lowerCode == "blocked" {
		return ErrCatPrecondition
	}
	if strings.Contains(lowerMsg, "connection refused") || strings.Contains(lowerMsg, "context deadline exceeded") ||
		strings.Contains(lowerMsg, "worker 502") || strings.Contains(lowerMsg, "worker 503") || strings.Contains(lowerMsg, "worker 504") {
		return ErrCatTransientInfra
	}
	return ErrCatExecutionFailed
}

// NormalizeErrorText strips volatile line numbers, sandbox script indices, and memory addresses
// so cosmetically different tracebacks map to the same root-cause fingerprint.
func NormalizeErrorText(msg string) string {
	cleaned := scriptRunRe.ReplaceAllString(msg, "run_N.py")
	cleaned = hexAddrRe.ReplaceAllString(cleaned, "0xADDR")
	cleaned = lineNumRe.ReplaceAllString(cleaned, ":LINE")
	cleaned = multiSpaceRe.ReplaceAllString(strings.TrimSpace(cleaned), " ")
	return cleaned
}

// ErrorFingerprint produces a deterministic digest for loop-escalation tracking.
func ErrorFingerprint(toolName, code, msg string) string {
	norm := strings.ToLower(strings.TrimSpace(toolName)) + "|" +
		strings.ToLower(strings.TrimSpace(code)) + "|" +
		NormalizeErrorText(msg)
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:8])
}

// ParseErrorPayload extracts (isErr, code, category, message) from a JSON tool result.
func ParseErrorPayload(raw string) (bool, string, ErrorCategory, string) {
	var structured struct {
		Status string `json:"status"`
		Error  struct {
			Code     string        `json:"code"`
			Category ErrorCategory `json:"category"`
			Message  string        `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(raw), &structured) == nil &&
		(structured.Status == "error" || structured.Error.Code != "") && structured.Error.Message != "" {
		cat := structured.Error.Category
		if cat == "" {
			cat = ClassifyError(structured.Error.Code, structured.Error.Message)
		}
		return true, structured.Error.Code, cat, structured.Error.Message
	}
	var plain struct {
		Status string `json:"status"`
		Error  string `json:"error"`
	}
	if json.Unmarshal([]byte(raw), &plain) == nil && plain.Status == "error" && plain.Error != "" {
		return true, "error", ClassifyError("error", plain.Error), plain.Error
	}
	return false, "", "", ""
}

// BuildErrorResult constructs a structured JSON error payload with category and recoverability metadata.
func BuildErrorResult(code, msg string, cat ErrorCategory) json.RawMessage {
	if cat == "" {
		cat = ClassifyError(code, msg)
	}
	body, _ := json.Marshal(map[string]any{
		"status": "error",
		"error": map[string]any{
			"code":        code,
			"category":    cat,
			"message":     msg,
			"recoverable": RecoverableByRetry(cat),
		},
	})
	return body
}

// InjectLoopEscalation attaches a targeted loop_warning to a repeated or infeasible error payload.
func InjectLoopEscalation(result json.RawMessage, streak int, cat ErrorCategory) json.RawMessage {
	var payload map[string]any
	if json.Unmarshal(result, &payload) != nil {
		return result
	}
	var hint string
	if cat == ErrCatDomainInfeasible {
		hint = "【不可逆边界阻塞】当前请求超出源数据物理或先验条件，继续微调参数重试不会改变结果；请改用满足有效边界的范围/方法，或直接如实向用户报告该限制。"
	} else if streak >= 2 {
		hint = fmt.Sprintf("【连续 %d 次触发同一错误】仅微调无关字段无法解决此问题；请严格按报错修正缺失或冲突的核心参数，或改用其他适用工具。", streak)
	} else {
		return result
	}
	if errObj, ok := payload["error"].(map[string]any); ok {
		errObj["loop_warning"] = hint
		errObj["category"] = string(cat)
		errObj["recoverable"] = RecoverableByRetry(cat)
	} else {
		payload["loop_warning"] = hint
	}
	updated, err := json.Marshal(payload)
	if err != nil {
		return result
	}
	return updated
}
