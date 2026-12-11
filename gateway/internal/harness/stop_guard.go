package harness

import (
	"regexp"
	"strings"
)

const (
	DefaultMaxTotalStopBlocks = 3
	DefaultMaxNoToolBlocks    = 2
)

// StopVerdict is the state-machine outcome of a BeforeStop evaluation.
type StopVerdict int

const (
	VerdictAllow StopVerdict = iota
	VerdictBlockContinue
	VerdictFailUnresolved
)

// StopHookState tracks per-run stop-hook activations to guarantee bounded termination
// while refusing to silently pass unresolved hard contract violations.
type StopHookState struct {
	StopHookActive          bool `json:"stop_hook_active"`
	TotalStopBlocks         int  `json:"total_stop_blocks"`
	MaxTotalStopBlocks      int  `json:"max_total_stop_blocks"`
	ConsecutiveNoToolBlocks int  `json:"consecutive_no_tool_blocks"`
	MaxNoToolBlocks         int  `json:"max_no_tool_blocks"`
}

// NewStopHookState creates a bounded StopHookState for a single run.
func NewStopHookState(maxTotalBlocks int) StopHookState {
	if maxTotalBlocks < 0 {
		maxTotalBlocks = DefaultMaxTotalStopBlocks
	}
	return StopHookState{
		MaxTotalStopBlocks: maxTotalBlocks,
		MaxNoToolBlocks:    DefaultMaxNoToolBlocks,
	}
}

// StopDecision separates hard evidence/contract violations from single-shot soft drop-off warnings.
type StopDecision struct {
	HardViolations []string
	SoftWarnings   []string
}

// EvaluateStop transitions StopHookState and decides whether to allow final delivery,
// force another repair turn, or fail the run with an explicit validation error.
func EvaluateStop(state *StopHookState, ranToolsSinceLastBlock bool, decision StopDecision) (StopVerdict, string) {
	if state.MaxNoToolBlocks <= 0 {
		state.MaxNoToolBlocks = DefaultMaxNoToolBlocks
	}
	if state.StopHookActive {
		if ranToolsSinceLastBlock {
			state.ConsecutiveNoToolBlocks = 0
		} else {
			state.ConsecutiveNoToolBlocks++
		}
	}
	if len(decision.HardViolations) == 0 && len(decision.SoftWarnings) == 0 {
		return VerdictAllow, ""
	}
	if len(decision.HardViolations) > 0 {
		budgetExhausted := state.TotalStopBlocks >= state.MaxTotalStopBlocks ||
			(state.StopHookActive && state.ConsecutiveNoToolBlocks >= state.MaxNoToolBlocks)
		if budgetExhausted {
			return VerdictFailUnresolved, strings.Join(decision.HardViolations, "\n")
		}
		state.StopHookActive = true
		state.TotalStopBlocks++
		combined := append([]string(nil), decision.HardViolations...)
		if !ranToolsSinceLastBlock && state.TotalStopBlocks == 1 {
			combined = append(combined, decision.SoftWarnings...)
		}
		return VerdictBlockContinue, strings.Join(combined, "\n")
	}
	// SoftWarnings only: fire at most once when !StopHookActive; re-entry unconditionally allows stop.
	if state.StopHookActive || state.MaxTotalStopBlocks <= 0 {
		return VerdictAllow, ""
	}
	state.StopHookActive = true
	state.TotalStopBlocks++
	return VerdictBlockContinue, strings.Join(decision.SoftWarnings, "\n")
}

// Domain-agnostic drop-off / unexecuted-promise detectors.
// Note: waitOnUserClauseRe replaces the former bare "后" pattern that falsely exempted phrases like "处理后的结果".
var (
	deferredActionRe = regexp.MustCompile(`(?i)(我先|我将|我会|我准备|接下来我|接下来将|下面我|现在我|下一步我将|我来|我先对|我将对|请稍候|将在下一轮|let me|first,? i'll|i will)[^。.\n]{0,48}(绘制|画|计算|处理|生成|执行|检查|读取|运行|分析|导出|分段|提取|比较|修正|重新|输出|继续|plot|compute|calculat|run|process|generat|fix)`)

	selfStagedPlanHeaderRe = regexp.MustCompile(`(?i)(?:^|\n)\s*(?:\*\*)?(?:工作计划|分析计划|执行计划|计划|plan)(?:\*\*)?\s*[：:]\s*[^\n]{4,140}(?:生成|计算|分段|切窗|提取|滤波|重采样|导出|绘制|比较|检查|segment|extract|filter|compute)`)

	nextTurnContinuationRe = regexp.MustCompile(`(?i)(请稍候|将在下一轮|下一轮(?:执行|运行|继续|修正|重新|输出)|下一步我将[^。.\n]{0,40}(?:执行|运行|修正|重新|计算|输出)|i will (?:run|execute|fix|recompute) [^.\n]{0,40} next)`)

	waitOnUserClauseRe = regexp.MustCompile(`(?i)(收到.{0,12}后|确认.{0,12}后|提供.{0,12}后|补充.{0,12}后|待.{0,16}后|你可以|您可以|请先|请上传|请提供|先说说|先告诉我|告诉我|帮(?:你|您)规划|随时(?:告诉|上传|发给|联系|告知|提问)|只要(?:你|您)|需要(?:你|您)|如果|若|一旦|如需|if |once |after you |when you |feel free to |you can |let me know|tell me |share |upload )`)

	admitsFailureRe = regexp.MustCompile(`(?i)(执行失败|无法完成|未能完成|工具报错|运行报错|因缺少|缺少必要|无法执行|不可用|无法计算|无法恢复|无法提取|不可逆|不满足前置|execution failed|unable to complete|failed to run|unavailable|cannot compute|infeasible)`)
)

// AnnouncesDeferredAction detects zero-tool replies that announce immediate work or stage a work plan
// without emitting tool_calls, while exempting genuine conditional plans waiting on user input.
func AnnouncesDeferredAction(answer string) bool {
	for _, match := range deferredActionRe.FindAllStringIndex(answer, -1) {
		start := strings.LastIndexAny(answer[:match[0]], "。.\n!?！？") + 1
		if !waitOnUserClauseRe.MatchString(answer[start:match[1]]) {
			return true
		}
	}
	for _, match := range selfStagedPlanHeaderRe.FindAllStringIndex(answer, -1) {
		if !waitOnUserClauseRe.MatchString(answer[match[0]:match[1]]) {
			return true
		}
	}
	return false
}

// PromisesNextTurnContinuation detects mid-run drop-offs promising to continue in a non-existent next turn.
func PromisesNextTurnContinuation(answer string) bool {
	for _, match := range nextTurnContinuationRe.FindAllStringIndex(answer, -1) {
		start := strings.LastIndexAny(answer[:match[0]], "。.\n!?！？") + 1
		if !waitOnUserClauseRe.MatchString(answer[start:match[1]]) {
			return true
		}
	}
	return false
}

// AdmitsExecutionFailure reports whether an answer honestly acknowledges tool failure or missing prerequisites.
func AdmitsExecutionFailure(answer string) bool {
	return admitsFailureRe.MatchString(answer)
}
